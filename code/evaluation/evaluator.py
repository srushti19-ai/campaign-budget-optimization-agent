"""Deterministic evaluator auditing output CSVs, evidence traces, constraints, and claims."""

from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_analyzer import CreativeCache
from db_loader import DatasetStore, load_requests_csv
from evidence_pack import build_case_evidence_pack
from models import CaseEvidencePack, MarketingRequest
from request_analyzer import analyze_request
from schema_validator import ALLOWED_METRIC_STATUSES, OUTPUT_CSV_HEADER


@dataclass(frozen=True)
class CaseEvaluationResult:
    """Audit result for one request row separating hard failures, warnings, and info notes."""

    case_id: str
    campaign_id: str
    verdict: str  # 'PASS', 'PASS_WITH_WARNINGS', 'FAIL'
    hard_failures: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    info_notes: tuple[str, ...] = ()
    checks_run: int = 0
    checks_passed: int = 0


@dataclass(frozen=True)
class RunEvaluationSummary:
    """Aggregate audit summary across all requests in a run."""

    requests_csv: str
    output_csv: str
    traces_jsonl: Optional[str]
    total_requests: int
    evaluated_rows: int
    pass_count: int
    warn_count: int
    fail_count: int
    run_level_failures: tuple[str, ...]
    run_level_warnings: tuple[str, ...]
    case_results: tuple[CaseEvaluationResult, ...] = field(default_factory=tuple)


def _load_traces(traces_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    if traces_path is None or not traces_path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        cid = obj.get("case_id")
        if cid:
            out[cid] = obj
    return out


def _parse_json_cell(raw: str, col_name: str, hard_failures: list[str]) -> Optional[list[Any]]:
    if "\n" in raw or "\r" in raw:
        hard_failures.append(f"{col_name} contains embedded newline (must be single-line compact JSON).")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        hard_failures.append(f"{col_name} invalid JSON: {exc}")
        return None
    if not isinstance(parsed, list):
        hard_failures.append(f"{col_name} must be a JSON array, got {type(parsed).__name__}.")
        return None
    return parsed


def _check_allocations_and_budget(
    row_allocs: list[Any],
    unalloc_raw: str,
    pack: CaseEvidencePack,
    hard_failures: list[str],
    warnings: list[str],
    info_notes: list[str],
) -> tuple[int, int]:
    checks = 0
    passed = 0
    cand_map = {(c.ad.ad_id, c.scope.scope_id): c for c in pack.candidates}
    scope_totals: dict[str, float] = {}
    total_alloc = 0.0

    # Check 1: Unallocated numeric validity & budget reconciliation
    checks += 1
    try:
        unalloc = float(unalloc_raw)
    except (TypeError, ValueError):
        hard_failures.append(f"Invalid unallocated_budget_usd: {unalloc_raw!r}")
        unalloc = -1.0

    for item in row_allocs:
        if not isinstance(item, dict):
            hard_failures.append(f"Allocation entry is not an object: {item!r}")
            continue
        ad_id = item.get("ad_variant_id")
        sc_obj = item.get("scope")
        sc_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        amt_raw = item.get("allocation_usd")
        if not ad_id or not sc_id or amt_raw is None:
            hard_failures.append(f"Allocation entry missing ad_variant_id/scope.scope_id/allocation_usd: {item}")
            continue
        amt = float(amt_raw)
        if amt <= 0:
            hard_failures.append(f"Non-positive allocation_usd {amt} for ({ad_id}, {sc_id}).")
            continue

        key = (ad_id, sc_id)
        if key not in cand_map:
            hard_failures.append(f"Allocated unknown/non-case candidate {key}.")
            continue

        cand = cand_map[key]
        if cand.scope.eligible != 1:
            hard_failures.append(f"Allocated to ineligible scope {sc_id} (eligible={cand.scope.eligible}).")
        if cand.ad.ad_source != "campaign":
            hard_failures.append(f"Allocated to non-campaign ad {ad_id} (source={cand.ad.ad_source}).")
        if not cand.is_fundable:
            hard_failures.append(f"Allocated non-fundable candidate {key}: {cand.exclusion_reasons}.")
        if cand.active_ad_limit is not None and cand.active_ad_limit.max_spend_usd is not None:
            if amt > cand.active_ad_limit.max_spend_usd + 1e-6:
                hard_failures.append(
                    f"Allocation ${amt} exceeds ad_limit ${cand.active_ad_limit.max_spend_usd} for {key}."
                )
        if cand.is_indivisible_block and cand.block_price_usd is not None:
            if abs(amt - cand.block_price_usd) > 1e-2:
                hard_failures.append(
                    f"Partial indivisible block allocation ${amt} != quoted ${cand.block_price_usd} for {key}."
                )
        scope_totals[sc_id] = scope_totals.get(sc_id, 0.0) + amt
        total_alloc += amt

    for sid, tot in scope_totals.items():
        sc = next((s for s in pack.eligible_scopes if s.scope_id == sid), None)
        if sc is None:
            hard_failures.append(f"Scope {sid} is not in eligible_scopes.")
        elif sc.max_spend_usd is not None and tot > sc.max_spend_usd + 1e-6:
            hard_failures.append(f"Scope {sid} total ${tot} exceeds max_spend_usd ${sc.max_spend_usd}.")

    if unalloc < -1e-6:
        hard_failures.append(f"Negative unallocated_budget_usd: {unalloc}.")
    elif abs((total_alloc + unalloc) - pack.request.budget_usd) > 1e-2:
        hard_failures.append(
            f"Budget mismatch: allocated ${total_alloc} + unallocated ${unalloc} != budget ${pack.request.budget_usd}."
        )
    else:
        passed += 1

    # Check 2: Objective alignment against optimal deterministic plan
    checks += 1
    opt_plan = pack.allocation_plan
    opt_map = {(a.ad_variant_id, a.scope_id): round(float(a.allocation_usd), 2) for a in opt_plan.allocations}
    got_map = {
        (item["ad_variant_id"], item["scope"]["scope_id"]): round(float(item["allocation_usd"]), 2)
        for item in row_allocs
        if isinstance(item, dict) and isinstance(item.get("scope"), dict) and "ad_variant_id" in item
    }
    if got_map == opt_map:
        passed += 1
    else:
        if total_alloc + 1e-2 < opt_plan.total_allocated_usd and not any(
            c.is_indivisible_block for c in pack.candidates
        ):
            hard_failures.append(
                f"Suboptimal budget utilization: allocated ${total_alloc} vs optimal ${opt_plan.total_allocated_usd}."
            )
        else:
            warnings.append(
                f"Allocation differs from deterministic optimal plan: got={got_map}, optimal={opt_map}."
            )
            passed += 1
        info_notes.append("Objective alignment differed from default tie-break/plan.")

    return checks, passed


def _check_decision_metrics(
    row_metrics: list[Any],
    pack: CaseEvidencePack,
    hard_failures: list[str],
    warnings: list[str],
) -> tuple[int, int]:
    checks = 1
    cand_map = {(c.ad.ad_id, c.scope.scope_id): c for c in pack.candidates}
    if not row_metrics and any(c.ad.ad_source == "campaign" for c in pack.candidates):
        hard_failures.append("decision_metrics_json is empty despite existing campaign deliveries.")
        return checks, 0

    metric_errors_before = len(hard_failures)
    for dm in row_metrics:
        if not isinstance(dm, dict):
            hard_failures.append("decision_metrics_json item is not an object.")
            continue
        ad_id = dm.get("ad_variant_id")
        sc_obj = dm.get("scope")
        sc_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        p = dm.get("primary")
        s = dm.get("secondary")
        if not ad_id or not sc_id or not isinstance(p, dict) or not isinstance(s, dict):
            hard_failures.append(f"decision_metrics entry missing required structure: {dm}")
            continue

        if p.get("status") not in ALLOWED_METRIC_STATUSES or s.get("status") not in ALLOWED_METRIC_STATUSES:
            hard_failures.append(f"Invalid metric status in {ad_id}/{sc_id}: {p.get('status')}, {s.get('status')}")
            continue

        cand = cand_map.get((ad_id, sc_id))
        if cand is None:
            hard_failures.append(f"decision_metrics references unknown candidate ({ad_id}, {sc_id}).")
            continue

        # Check pending vs confirmed zero confusion
        if cand.primary_status == "pending" and p.get("value") is not None:
            hard_failures.append(f"Pending primary metric for ({ad_id}, {sc_id}) must use null, got {p.get('value')}.")
        if cand.secondary_status == "pending" and (s.get("value") is not None or s.get("meets_limit") is not None):
            hard_failures.append(f"Pending secondary metric for ({ad_id}, {sc_id}) must have null value & meets_limit.")
        if p.get("status") != cand.primary_status:
            hard_failures.append(f"Primary status mismatch ({ad_id}, {sc_id}): {p.get('status')} != {cand.primary_status}")
        elif p.get("value") is not None and cand.primary_value is not None:
            if abs(float(p["value"]) - float(cand.primary_value)) > 0.02:
                hard_failures.append(f"Primary value mismatch ({ad_id}, {sc_id}): {p['value']} != {cand.primary_value}")

        if s.get("status") != cand.secondary_status:
            hard_failures.append(f"Secondary status mismatch ({ad_id}, {sc_id}): {s.get('status')} != {cand.secondary_status}")
        elif s.get("value") is not None and cand.secondary_value is not None:
            if abs(float(s["value"]) - float(cand.secondary_value)) > 0.02:
                hard_failures.append(f"Secondary value mismatch ({ad_id}, {sc_id}): {s['value']} != {cand.secondary_value}")

        if s.get("meets_limit") != cand.meets_limit:
            hard_failures.append(f"meets_limit mismatch ({ad_id}, {sc_id}): {s.get('meets_limit')} != {cand.meets_limit}")
        if s.get("operator") != cand.secondary_operator:
            warnings.append(f"Secondary operator mismatch ({ad_id}, {sc_id}): {s.get('operator')} != {cand.secondary_operator}")

    return checks, (1 if len(hard_failures) == metric_errors_before else 0)


def _check_evidence_and_cutoff(
    row_refs: list[Any],
    pack: CaseEvidencePack,
    trace: Optional[dict[str, Any]],
    hard_failures: list[str],
    warnings: list[str],
) -> tuple[int, int]:
    checks = 1
    before = len(hard_failures)
    if not row_refs:
        hard_failures.append("evidence_refs_json must not be empty.")
        return checks, 0

    allowed = set(pack.source_ids)
    excluded_future = {x for vals in pack.excluded_future_records.values() for x in vals}
    cited_ids: set[str] = set()

    for er in row_refs:
        if not isinstance(er, dict) or not er.get("source_id") or not str(er.get("detail", "")).strip():
            hard_failures.append(f"Invalid evidence_ref object: {er}")
            continue
        sid = er["source_id"]
        cited_ids.add(sid)
        if sid in excluded_future:
            hard_failures.append(f"Post-cutoff leakage: cited excluded future source_id {sid} (as_of={pack.request.as_of}).")
        elif sid not in allowed:
            hard_failures.append(f"Invalid/unverified evidence source_id: {sid}.")

    if pack.request.case_id not in cited_ids:
        warnings.append(f"evidence_refs_json does not explicitly cite request {pack.request.case_id}.")

    for alloc in pack.allocation_plan.allocations:
        if alloc.scope_id not in cited_ids:
            warnings.append(f"Funded scope {alloc.scope_id} is not cited in evidence_refs_json.")

    if trace is not None:
        tr_sources = set(trace.get("retrieved_source_ids") or ())
        leaked_tr = tr_sources & excluded_future
        if leaked_tr:
            hard_failures.append(f"Trace retrieved post-cutoff IDs: {sorted(leaked_tr)}")
        if trace.get("validation_passed") is not True:
            hard_failures.append("Trace validation_passed is not True.")

    return checks, (1 if len(hard_failures) == before else 0)


def _check_comparisons_and_creatives(
    row_comps: list[Any],
    row_creatives: list[Any],
    pack: CaseEvidencePack,
    creative_cache: Optional[CreativeCache],
    hard_failures: list[str],
    warnings: list[str],
) -> tuple[int, int]:
    checks = 2
    passed = 0
    ra = analyze_request(pack)

    # Check 1: Comparisons & test feasibility
    comp_before = len(hard_failures)
    expected_ab = {comp.comparison_id: comp for comp in pack.ab_comparisons}
    seen_analyzed: set[str] = set()
    has_proposed = False

    for cp in row_comps:
        if not isinstance(cp, dict):
            hard_failures.append("comparisons_json item is not an object.")
            continue
        st = cp.get("status")
        if st not in ("analyzed", "proposed"):
            hard_failures.append(f"Invalid comparison status: {st}")
            continue
        for lk in ("arms", "varied", "held_fixed"):
            if not isinstance(cp.get(lk), list) or not all(isinstance(x, str) for x in cp[lk]):
                hard_failures.append(f"Comparison field {lk} must be a list of strings.")
        if st == "analyzed":
            cid = cp.get("comparison_id")
            if cid not in expected_ab:
                hard_failures.append(f"Analyzed comparison_id {cid!r} not in case evidence.")
                continue
            seen_analyzed.add(cid)
            exp_arms = [a.arm_id for a in expected_ab[cid].arms]
            if cp.get("arms") != exp_arms:
                hard_failures.append(f"Comparison {cid} arms mismatch: {cp.get('arms')} != {exp_arms}")
            if not str(cp.get("finding", "")).strip():
                hard_failures.append(f"Comparison {cid} missing finding.")
        elif st == "proposed":
            has_proposed = True
            if cp.get("comparison_id") is not None:
                hard_failures.append("Proposed comparison must have comparison_id: null.")
            if not str(cp.get("decision_rule", "")).strip():
                hard_failures.append("Proposed comparison missing decision_rule.")
            if ra.primary_test_option is not None:
                opt = ra.primary_test_option
                if "estimated_cost_usd" in cp and opt.estimated_cost_usd is not None:
                    if abs(float(cp["estimated_cost_usd"]) - opt.estimated_cost_usd) > 0.01:
                        hard_failures.append(
                            f"Proposed test estimated_cost_usd {cp['estimated_cost_usd']} != {opt.estimated_cost_usd}"
                        )
                elif opt.estimated_cost_usd is not None:
                    warnings.append("Proposed test omits estimated_cost_usd despite request/limit pricing.")
                if "fits_budget" in cp and cp["fits_budget"] != opt.fits_budget:
                    hard_failures.append(f"Proposed test fits_budget {cp['fits_budget']} != {opt.fits_budget}")
                if opt.fits_deadline is not None and "fits_deadline" in cp and cp["fits_deadline"] != opt.fits_deadline:
                    hard_failures.append(f"Proposed test fits_deadline {cp['fits_deadline']} != {opt.fits_deadline}")

    if expected_ab and not seen_analyzed:
        warnings.append(f"Case has completed A/B comparisons {sorted(expected_ab)} not summarized in comparisons_json.")
    if ra.asks_for_test_proposal and not has_proposed:
        warnings.append("Request asks for a proposed test, but comparisons_json has no proposed entry.")

    if len(hard_failures) == comp_before:
        passed += 1

    # Check 2: Creative recommendations & unsupported-claim grounding
    cr_before = len(hard_failures)
    valid_ad_ids = (
        {c.ad.ad_id for c in pack.candidates}
        | {a.ad_id for a in pack.campaign_ads}
        | {pb.ad.ad_id for pb in pack.peer_benchmarks}
    )
    allowed_sources = set(pack.source_ids)

    for cr in row_creatives:
        if not isinstance(cr, dict):
            hard_failures.append("creative_recommendations_json item is not an object.")
            continue
        for rk in ("ad_variant_id", "element", "proposed_change"):
            if rk not in cr:
                hard_failures.append(f"creative_recommendation missing {rk}.")
        ad_vid = cr.get("ad_variant_id")
        if ad_vid is not None and ad_vid not in valid_ad_ids:
            hard_failures.append(f"Invalid ad_variant_id in creative_recommendations_json: {ad_vid}")
        src_id = cr.get("source_id")
        if src_id is not None and src_id not in allowed_sources:
            hard_failures.append(f"Invalid source_id in creative_recommendations_json: {src_id}")

        # Verify OCR / timestamp claims when creative_cache or video_segments exist
        ref = str(cr.get("reference") or "")
        if "OCR:" in ref and creative_cache is not None and ad_vid is not None:
            ad_rec = None
            for cand in pack.candidates:
                if cand.ad.ad_id == ad_vid:
                    ad_rec = cand.ad
                    break
            if ad_rec is not None:
                all_ocr = " ".join(
                    (creative_cache.get(mp).ocr_text if creative_cache.get(mp) else "")
                    for mp in ad_rec.media_paths
                )
                snippet = ref.split("OCR:", 1)[1].split(";")[0].strip()[:30]
                if snippet and snippet not in all_ocr:
                    # Also check bottom_25_pct_ocr
                    bot_ocr = " ".join(
                        (creative_cache.get(mp).spatial_regions.get("bottom_25_pct_ocr", "") if creative_cache.get(mp) else "")
                        for mp in ad_rec.media_paths
                    )
                    if snippet not in bot_ocr:
                        hard_failures.append(f"Unsupported OCR claim in reference for {ad_vid}: {snippet!r}")

        if src_id and str(src_id).startswith("video-segment_"):
            all_segs = {s.segment_report_id: s for segs in pack.video_segments.values() for s in segs}
            if src_id in all_segs and re.search(r"\d{2}:\d{2}", ref):
                exp_range = all_segs[src_id].timestamp_range
                if exp_range not in ref:
                    warnings.append(f"Timestamp reference {ref!r} differs from {src_id} range {exp_range!r}.")

    if len(hard_failures) == cr_before:
        passed += 1

    return checks, passed


def evaluate_case_row(
    request: MarketingRequest,
    csv_row: dict[str, str],
    store: DatasetStore,
    trace: Optional[dict[str, Any]] = None,
    creative_cache: Optional[CreativeCache] = None,
) -> CaseEvaluationResult:
    """Audit one output.csv row against deterministic CaseEvidencePack and optional trace."""
    hard_failures: list[str] = []
    warnings: list[str] = []
    info_notes: list[str] = []
    checks = 0
    passed = 0

    pack = build_case_evidence_pack(request, store, creative_cache=creative_cache)
    if pack.excluded_future_records:
        cnt_excl = sum(len(v) for v in pack.excluded_future_records.values())
        info_notes.append(f"Filtered {cnt_excl} post-cutoff record(s) after as_of={request.as_of}.")

    # Parse 5 JSON columns
    checks += 1
    allocs = _parse_json_cell(csv_row.get("allocations_json", ""), "allocations_json", hard_failures)
    metrics = _parse_json_cell(csv_row.get("decision_metrics_json", ""), "decision_metrics_json", hard_failures)
    creatives = _parse_json_cell(csv_row.get("creative_recommendations_json", ""), "creative_recommendations_json", hard_failures)
    comps = _parse_json_cell(csv_row.get("comparisons_json", ""), "comparisons_json", hard_failures)
    refs = _parse_json_cell(csv_row.get("evidence_refs_json", ""), "evidence_refs_json", hard_failures)
    if all(x is not None for x in (allocs, metrics, creatives, comps, refs)):
        passed += 1

    rationale = str(csv_row.get("rationale") or "").strip()
    checks += 1
    if not rationale:
        hard_failures.append("rationale is empty.")
    else:
        passed += 1

    if allocs is not None:
        c_n, p_n = _check_allocations_and_budget(
            allocs, csv_row.get("unallocated_budget_usd", ""), pack, hard_failures, warnings, info_notes
        )
        checks += c_n
        passed += p_n

    if metrics is not None:
        c_n, p_n = _check_decision_metrics(metrics, pack, hard_failures, warnings)
        checks += c_n
        passed += p_n

    if refs is not None:
        c_n, p_n = _check_evidence_and_cutoff(refs, pack, trace, hard_failures, warnings)
        checks += c_n
        passed += p_n

    if comps is not None and creatives is not None:
        c_n, p_n = _check_comparisons_and_creatives(
            comps, creatives, pack, creative_cache, hard_failures, warnings
        )
        checks += c_n
        passed += p_n

    verdict = "FAIL" if hard_failures else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    return CaseEvaluationResult(
        case_id=request.case_id,
        campaign_id=request.campaign_id,
        verdict=verdict,
        hard_failures=tuple(hard_failures),
        warnings=tuple(warnings),
        info_notes=tuple(info_notes),
        checks_run=checks,
        checks_passed=passed,
    )


def evaluate_run(
    dataset_dir: Path,
    requests_csv: Path,
    output_csv: Path,
    traces_jsonl: Optional[Path] = None,
    cache_path: Optional[Path] = None,
) -> RunEvaluationSummary:
    """Run complete deterministic evaluation over an output CSV and optional traces."""
    store = DatasetStore(dataset_dir)
    requests = load_requests_csv(requests_csv)
    req_by_id = {r.case_id: r for r in requests}
    traces = _load_traces(traces_jsonl)
    creative_cache = CreativeCache(cache_path) if (cache_path and cache_path.exists()) else None

    run_failures: list[str] = []
    run_warnings: list[str] = []

    if not output_csv.exists():
        run_failures.append(f"Missing output CSV: {output_csv}")
        return RunEvaluationSummary(
            requests_csv=str(requests_csv),
            output_csv=str(output_csv),
            traces_jsonl=str(traces_jsonl) if traces_jsonl else None,
            total_requests=len(requests),
            evaluated_rows=0,
            pass_count=0,
            warn_count=0,
            fail_count=len(requests),
            run_level_failures=tuple(run_failures),
            run_level_warnings=tuple(run_warnings),
        )

    raw_bytes = output_csv.read_bytes()
    if b"\r\n" in raw_bytes:
        run_warnings.append("Output CSV contains CRLF line endings (submission requires LF).")

    with output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        all_rows = list(reader)

    if not all_rows:
        run_failures.append("Output CSV is empty.")
        return RunEvaluationSummary(
            requests_csv=str(requests_csv),
            output_csv=str(output_csv),
            traces_jsonl=str(traces_jsonl) if traces_jsonl else None,
            total_requests=len(requests),
            evaluated_rows=0,
            pass_count=0,
            warn_count=0,
            fail_count=len(requests),
            run_level_failures=tuple(run_failures),
            run_level_warnings=tuple(run_warnings),
        )

    header = all_rows[0]
    if header != OUTPUT_CSV_HEADER:
        run_failures.append(f"Header mismatch: {header} != {OUTPUT_CSV_HEADER}")

    data_rows = all_rows[1:]
    seen_ids: dict[str, int] = {}
    rows_by_id: dict[str, dict[str, str]] = {}

    for idx, row_vals in enumerate(data_rows, start=2):
        if len(row_vals) != len(OUTPUT_CSV_HEADER):
            run_failures.append(f"Row {idx} column count {len(row_vals)} != {len(OUTPUT_CSV_HEADER)}")
            continue
        row_dict = dict(zip(OUTPUT_CSV_HEADER, row_vals))
        cid = row_dict["case_id"].strip()
        seen_ids[cid] = seen_ids.get(cid, 0) + 1
        rows_by_id[cid] = row_dict

    dup_ids = sorted(cid for cid, cnt in seen_ids.items() if cnt > 1)
    if dup_ids:
        run_failures.append(f"Duplicate case_ids ({len(dup_ids)}): {dup_ids[:10]}")

    missing_ids = sorted(set(req_by_id) - set(rows_by_id))
    if missing_ids:
        run_failures.append(f"Missing case_ids ({len(missing_ids)}): {missing_ids[:10]}")

    extra_ids = sorted(set(rows_by_id) - set(req_by_id))
    if extra_ids:
        run_failures.append(f"Unexpected extra case_ids ({len(extra_ids)}): {extra_ids[:10]}")

    case_results: list[CaseEvaluationResult] = []
    for req in requests:
        if req.case_id not in rows_by_id:
            case_results.append(
                CaseEvaluationResult(
                    case_id=req.case_id,
                    campaign_id=req.campaign_id,
                    verdict="FAIL",
                    hard_failures=(f"Missing output row for {req.case_id}.",),
                    checks_run=1,
                    checks_passed=0,
                )
            )
            continue
        res = evaluate_case_row(
            request=req,
            csv_row=rows_by_id[req.case_id],
            store=store,
            trace=traces.get(req.case_id),
            creative_cache=creative_cache,
        )
        case_results.append(res)

    pass_cnt = sum(1 for r in case_results if r.verdict == "PASS")
    warn_cnt = sum(1 for r in case_results if r.verdict == "PASS_WITH_WARNINGS")
    fail_cnt = sum(1 for r in case_results if r.verdict == "FAIL")

    return RunEvaluationSummary(
        requests_csv=str(requests_csv),
        output_csv=str(output_csv),
        traces_jsonl=str(traces_jsonl) if traces_jsonl else None,
        total_requests=len(requests),
        evaluated_rows=len(data_rows),
        pass_count=pass_cnt,
        warn_count=warn_cnt,
        fail_count=fail_cnt,
        run_level_failures=tuple(run_failures),
        run_level_warnings=tuple(run_warnings),
        case_results=tuple(case_results),
    )


def render_evaluation_markdown(
    summary: RunEvaluationSummary,
    run_label: str = "Evaluation Run",
    test_suite_summary: Optional[str] = None,
) -> str:
    """Format RunEvaluationSummary into code/evaluation/evaluation.md."""
    total_checks = sum(r.checks_run for r in summary.case_results)
    passed_checks = sum(r.checks_passed for r in summary.case_results)
    lines: list[str] = [
        f"# Evaluation Report — {run_label}",
        "",
        "## Summary",
        "",
        f"- **Requests file:** `{summary.requests_csv}`",
        f"- **Evaluated CSV:** `{summary.output_csv}`",
        f"- **Traces file:** `{summary.traces_jsonl or 'none'}`",
        f"- **Total requests:** {summary.total_requests} (CSV rows: {summary.evaluated_rows})",
        f"- **Verdicts:** **PASS:** {summary.pass_count} | **PASS_WITH_WARNINGS:** {summary.warn_count} | **FAIL:** {summary.fail_count}",
        f"- **Deterministic checks passed:** {passed_checks} / {total_checks}",
        f"- **Run-level hard failures:** {len(summary.run_level_failures)}",
        f"- **Run-level warnings:** {len(summary.run_level_warnings)}",
    ]
    if test_suite_summary:
        lines.append(f"- **Automated unit/integration test suite:** {test_suite_summary}")

    if summary.run_level_failures:
        lines.extend(["", "## Run-Level Failures", ""])
        for f in summary.run_level_failures:
            lines.append(f"- **FAIL:** {f}")

    if summary.run_level_warnings:
        lines.extend(["", "## Run-Level Warnings", ""])
        for w in summary.run_level_warnings:
            lines.append(f"- **WARN:** {w}")

    lines.extend([
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | campaign_id | verdict | checks | hard_failures | warnings | notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in summary.case_results:
        hf = "; ".join(r.hard_failures).replace("|", "/") if r.hard_failures else "None"
        wn = "; ".join(r.warnings).replace("|", "/") if r.warnings else "None"
        inf = "; ".join(r.info_notes).replace("|", "/") if r.info_notes else "None"
        lines.append(
            f"| {r.case_id} | {r.campaign_id} | {r.verdict} | {r.checks_passed}/{r.checks_run} | {hf} | {wn} | {inf} |"
        )
    return "\n".join(lines) + "\n"

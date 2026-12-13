"""Structured CaseEvidencePack builder integrating retrieval, cutoff filtering, metrics, and allocation."""

from __future__ import annotations

from dataclasses import replace
import re
from typing import Any, Optional

from allocator import compute_effective_cap, project_block_outcomes, solve_allocation
from db_loader import DatasetStore
from metrics import (
    compute_primary_metric,
    compute_secondary_status,
    compute_sensitivity,
    evaluate_delivery,
    is_indivisible_block_limit,
    parse_min_confirmed_outcomes,
    pool_candidate_deliveries,
)
from models import (
    ABArmSummary,
    ABComparisonEvidence,
    AdRecord,
    CandidateEvaluation,
    CaseEvidencePack,
    CaseScope,
    DeliveryEvaluation,
    MarketingRequest,
    PeerBenchmarkEvidence,
    VideoSegmentMetric,
)
from time_filter import (
    filter_ab_rows_as_of,
    filter_deliveries_as_of,
    filter_video_segments_as_of,
    resolve_ad_limits_as_of,
    resolve_outcome_reports_as_of,
    resolve_secondary_report_as_of,
)


def _build_ab_comparisons(
    request: MarketingRequest,
    store: DatasetStore,
    case_delivery_ids: set[str],
    excluded_future: dict[str, list[str]],
) -> tuple[ABComparisonEvidence, ...]:
    """Build time-filtered A/B comparison summaries for comparisons linked to case deliveries."""
    relevant_comp_ids: set[str] = set()
    for did in case_delivery_ids:
        relevant_comp_ids |= store.comparisons_by_delivery.get(did, set())

    comparisons: list[ABComparisonEvidence] = []
    for cid in sorted(relevant_comp_ids):
        raw_rows = store.ab_rows_by_comparison.get(cid, [])
        valid_rows, excl_rows = filter_ab_rows_as_of(raw_rows, request.as_of)
        if excl_rows:
            excluded_future.setdefault("ab_tests", []).extend(excl_rows)
        if not valid_rows:
            continue

        arms_map: dict[str, list] = {}
        for r in valid_rows:
            arms_map.setdefault(r.arm_id, []).append(r)

        arm_summaries: list[ABArmSummary] = []
        source_ids: list[str] = [cid]
        for arm_id in sorted(arms_map):
            rows = arms_map[arm_id]
            d_ids = tuple(sorted({r.delivery_id for r in rows}))
            ad_ids_list: list[str] = []
            scope_ids_list: list[str] = []
            deliv_evals: list[DeliveryEvaluation] = []
            rep_ids: list[str] = []

            for did in d_ids:
                d = store.deliveries_by_id.get(did)
                if d is None or d.delivery_date > request.as_of:
                    continue
                if d.ad_id not in ad_ids_list:
                    ad_ids_list.append(d.ad_id)
                if d.scope_id not in scope_ids_list:
                    scope_ids_list.append(d.scope_id)

                raw_outs = store.outcomes_by_delivery.get(did, [])
                out_map, excl_o = resolve_outcome_reports_as_of(raw_outs, request.as_of)
                if excl_o:
                    excluded_future.setdefault("outcome_reports", []).extend(excl_o)

                raw_secs = store.secondary_by_delivery.get(did, [])
                sec_rep, excl_s = resolve_secondary_report_as_of(
                    raw_secs, request.secondary_metric, request.as_of
                )
                if excl_s:
                    excluded_future.setdefault("secondary_reports", []).extend(excl_s)

                de = evaluate_delivery(
                    delivery=d,
                    outcome_by_event=out_map,
                    secondary_report=sec_rep,
                    request=request,
                    unit_value_usd=request.outcome_value_usd,
                )
                deliv_evals.append(de)
                rep_ids.append(did)
                if de.outcome_report is not None:
                    rep_ids.append(de.outcome_report.report_id)
                if de.secondary_report is not None:
                    rep_ids.append(de.secondary_report.report_id)

            total_spend = round(sum(de.delivery.spend_usd for de in deliv_evals), 2)
            if deliv_evals and all(
                de.outcome_report is not None and de.outcome_report.count is not None
                for de in deliv_evals
            ):
                total_out: Optional[int] = sum(de.qualifying_outcomes or 0 for de in deliv_evals)
                _, p_val, _, p_status = compute_primary_metric(
                    objective=request.objective,
                    spend_usd=total_spend,
                    qualifying_outcomes=total_out,
                    outcome_status="confirmed",
                    unit_value_usd=request.outcome_value_usd,
                    incentive_cost_usd=request.incentive_cost_usd or 0.0,
                )
            elif any(de.outcome_report is not None and de.outcome_report.count is None for de in deliv_evals):
                total_out = None
                p_val = None
                p_status = "pending"
            else:
                total_out = None
                p_val = None
                p_status = "unavailable"

            sec_reps = [de.secondary_report for de in deliv_evals]
            if sec_reps and all(sr is not None and sr.numerator is not None and sr.denominator is not None for sr in sec_reps):
                s_num: Optional[int] = sum(sr.numerator for sr in sec_reps if sr is not None and sr.numerator is not None)
                s_den: Optional[int] = sum(sr.denominator for sr in sec_reps if sr is not None and sr.denominator is not None)
                if s_den and s_den > 0 and s_num is not None:
                    from metrics import evaluate_secondary_operator
                    s_val: Optional[float] = round(100.0 * s_num / s_den, 2)
                    s_status = "confirmed"
                    meets: Optional[bool] = evaluate_secondary_operator(
                        s_num, s_den, request.secondary_operator, request.secondary_limit_pct
                    )
                else:
                    s_val, s_status, meets = None, "unavailable", None
            elif any(sr is not None and sr.numerator is None for sr in sec_reps):
                s_num = None
                s_den = sum(sr.denominator for sr in sec_reps if sr is not None and sr.denominator is not None) or None
                s_val, s_status, meets = None, "pending", None
            else:
                s_num = s_den = None
                s_val, s_status, meets = None, "unavailable", None

            source_ids.extend(rep_ids)
            arm_summaries.append(
                ABArmSummary(
                    arm_id=arm_id,
                    ad_ids=tuple(ad_ids_list),
                    delivery_ids=d_ids,
                    scope_ids=tuple(scope_ids_list),
                    spend_usd=total_spend,
                    qualifying_outcomes=total_out,
                    primary_value=p_val,
                    primary_status=p_status,
                    secondary_numerator=s_num,
                    secondary_denominator=s_den,
                    secondary_value=s_val,
                    secondary_status=s_status,
                    meets_limit=meets,
                    assignment_methods=tuple(dict.fromkeys(r.assignment_method for r in rows)),
                    changed_elements=tuple(dict.fromkeys(r.changed_element for r in rows)),
                    held_fixed_notes=tuple(dict.fromkeys(r.held_fixed for r in rows)),
                    report_ids=tuple(dict.fromkeys(rep_ids)),
                )
            )

        all_settled = all(
            a.primary_status == "confirmed" and a.secondary_status == "confirmed"
            for a in arm_summaries
        )
        comparisons.append(
            ABComparisonEvidence(
                comparison_id=cid,
                reported_on=max(r.reported_on for r in valid_rows),
                arms=tuple(arm_summaries),
                all_arms_settled=all_settled,
                source_ids=tuple(dict.fromkeys(source_ids)),
            )
        )

    return tuple(comparisons)


def _build_peer_benchmarks(
    request: MarketingRequest,
    store: DatasetStore,
    peer_ads: list[AdRecord],
    excluded_future: dict[str, list[str]],
) -> tuple[PeerBenchmarkEvidence, ...]:
    """Gather peer ad deliveries and reports visible by as_of for benchmark context."""
    benchmarks: list[PeerBenchmarkEvidence] = []
    for ad in sorted(peer_ads, key=lambda a: a.ad_id):
        raw_delivs = store.deliveries_by_ad.get(ad.ad_id, [])
        valid_delivs, excl_d = filter_deliveries_as_of(raw_delivs, request.as_of)
        if excl_d:
            excluded_future.setdefault("deliveries", []).extend(excl_d)

        evals: list[DeliveryEvaluation] = []
        scopes_used: list[CaseScope] = []
        seen_scopes: set[str] = set()
        src_ids: list[str] = [ad.ad_id]

        for d in valid_delivs:
            sc = store.scopes_by_id.get(d.scope_id)
            if sc is not None and sc.scope_id not in seen_scopes:
                scopes_used.append(sc)
                seen_scopes.add(sc.scope_id)
                src_ids.append(sc.scope_id)

            out_map, excl_o = resolve_outcome_reports_as_of(
                store.outcomes_by_delivery.get(d.delivery_id, []), request.as_of
            )
            if excl_o:
                excluded_future.setdefault("outcome_reports", []).extend(excl_o)

            sec_rep, excl_s = resolve_secondary_report_as_of(
                store.secondary_by_delivery.get(d.delivery_id, []),
                request.secondary_metric,
                request.as_of,
            )
            if excl_s:
                excluded_future.setdefault("secondary_reports", []).extend(excl_s)

            de = evaluate_delivery(
                delivery=d,
                outcome_by_event=out_map,
                secondary_report=sec_rep,
                request=request,
                unit_value_usd=request.outcome_value_usd,
            )
            evals.append(de)
            src_ids.append(d.delivery_id)
            if de.outcome_report is not None:
                src_ids.append(de.outcome_report.report_id)
            if de.secondary_report is not None:
                src_ids.append(de.secondary_report.report_id)

        benchmarks.append(
            PeerBenchmarkEvidence(
                ad=ad,
                deliveries=tuple(evals),
                scopes=tuple(scopes_used),
                source_ids=tuple(dict.fromkeys(src_ids)),
            )
        )
    return tuple(benchmarks)


def _extract_placement_requirement(question: str) -> Optional[str]:
    m = re.search(
        r"Placement\s+approval\s+requires\s+the\s+shipped\s+creative\s+to\s+use\s+([^\.]+)\.",
        question,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _score_creative_match(req_phrase: str, ad: AdRecord, creative_cache: Any = None) -> int:
    neg_tokens: list[str] = []
    pos_text = req_phrase
    m_neg = re.search(r"\b(?:with\s+no|without)\s+(.+)$", req_phrase, re.IGNORECASE)
    if m_neg:
        pos_text = req_phrase[: m_neg.start()].strip()
        neg_tokens = [
            t.lower()[:5] for t in re.findall(r"[a-z0-9]+", m_neg.group(1)) if len(t) > 2
        ]

    stop = {
        "and", "the", "to", "a", "an", "with", "for", "in", "of", "or",
        "creative", "copy", "visual", "wording", "message", "video", "still", "proof",
    }
    raw_toks = [t for t in re.findall(r"[A-Za-z0-9]+", pos_text) if t.lower() not in stop]
    stems = [t.lower()[:5] if len(t) > 5 else t.lower() for t in raw_toks]
    bigrams = [f"{raw_toks[i].lower()} {raw_toks[i + 1].lower()}" for i in range(len(raw_toks) - 1)]
    proper_phrases = [
        m.group(0).lower()
        for m in re.finditer(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)+\b", pos_text)
    ]

    ocr_parts: list[str] = []
    if creative_cache is not None:
        for mp in ad.media_paths:
            rec = creative_cache.get(mp)
            if rec is not None and getattr(rec, "ocr_text", ""):
                ocr_parts.append(rec.ocr_text)

    hay_norm = re.sub(
        r"[-_/]+",
        " ",
        " ".join([ad.ad_copy, ad.cta, " ".join(ad.media_paths), " ".join(ocr_parts)]).lower(),
    )

    score = 0
    for st in stems:
        if st in hay_norm:
            score += 1
    for bg in bigrams:
        if bg in hay_norm:
            score += 3
    for pp in proper_phrases:
        if pp in hay_norm:
            score += 4
    for nt in neg_tokens:
        if nt in hay_norm:
            score -= 10
    return score


def _apply_placement_creative_filter(
    request: MarketingRequest,
    candidates: list[CandidateEvaluation],
    creative_cache: Any = None,
) -> list[CandidateEvaluation]:
    req_phrase = _extract_placement_requirement(request.question)
    if not req_phrase:
        return candidates

    by_scope: dict[str, list[tuple[int, int]]] = {}
    scores: dict[int, int] = {}
    for idx, c in enumerate(candidates):
        if c.is_fundable:
            sc = _score_creative_match(req_phrase, c.ad, creative_cache=creative_cache)
            scores[idx] = sc
            by_scope.setdefault(c.scope.scope_id, []).append((sc, idx))

    disqualified: set[int] = set()
    for items in by_scope.values():
        if len(items) < 2:
            continue
        best_score = max(sc for sc, _ in items)
        for sc, idx in items:
            if sc < best_score:
                disqualified.add(idx)

    if not disqualified:
        return candidates

    updated: list[CandidateEvaluation] = []
    for idx, c in enumerate(candidates):
        if idx in disqualified:
            updated.append(
                replace(
                    c,
                    is_fundable=False,
                    exclusion_reasons=c.exclusion_reasons + ("fails_placement_creative_requirement",),
                )
            )
        else:
            updated.append(c)
    return updated


def build_case_evidence_pack(
    request: MarketingRequest,
    store: DatasetStore,
    creative_cache: Any = None,
) -> CaseEvidencePack:
    """Construct a complete, time-aware CaseEvidencePack for one marketing request."""
    brief = store.briefs.get(request.campaign_id)
    if brief is None:
        raise KeyError(f"Missing campaign brief for {request.campaign_id}")

    scopes = store.scopes_by_case.get(request.case_id, [])
    eligible_scopes = tuple(sorted((s for s in scopes if s.eligible == 1), key=lambda s: s.scope_id))
    ineligible_scopes = tuple(sorted((s for s in scopes if s.eligible != 1), key=lambda s: s.scope_id))

    all_ads = store.ads_by_campaign.get(request.campaign_id, [])
    campaign_ads = tuple(sorted((a for a in all_ads if a.ad_source == "campaign"), key=lambda a: a.ad_id))
    peer_ads = [a for a in all_ads if a.ad_source == "peer"]

    excluded_future: dict[str, list[str]] = {}
    min_outcomes_req = parse_min_confirmed_outcomes(request.question)

    candidates: list[CandidateEvaluation] = []
    case_delivery_ids: set[str] = set()
    video_segments_map: dict[str, tuple[VideoSegmentMetric, ...]] = {}
    pack_sources: list[str] = [request.case_id]

    for sc in sorted(scopes, key=lambda s: s.scope_id):
        pack_sources.append(sc.scope_id)
        raw_delivs = store.deliveries_by_scope.get(sc.scope_id, [])
        valid_delivs, excl_d = filter_deliveries_as_of(raw_delivs, request.as_of)
        if excl_d:
            excluded_future.setdefault("deliveries", []).extend(excl_d)

        delivs_by_ad: dict[str, list] = {}
        for d in valid_delivs:
            case_delivery_ids.add(d.delivery_id)
            delivs_by_ad.setdefault(d.ad_id, []).append(d)

            raw_segs = store.video_segments_by_delivery.get(d.delivery_id, [])
            if raw_segs:
                valid_segs, excl_v = filter_video_segments_as_of(raw_segs, request.as_of)
                if excl_v:
                    excluded_future.setdefault("video_segment_metrics", []).extend(excl_v)
                if valid_segs:
                    video_segments_map[d.delivery_id] = tuple(valid_segs)

        for ad_id in sorted(delivs_by_ad):
            ad = store.ads_by_id.get(ad_id)
            if ad is None:
                continue

            raw_limits = store.ad_limits_by_scope_ad.get((sc.scope_id, ad_id), [])
            lim_res = resolve_ad_limits_as_of(raw_limits, request.as_of)
            if lim_res.excluded_post_cutoff_ids:
                excluded_future.setdefault("ad_limits", []).extend(lim_res.excluded_post_cutoff_ids)

            active_lim = lim_res.active_limit
            deliv_evals: list[DeliveryEvaluation] = []
            cand_sources: list[str] = [request.case_id, sc.scope_id, ad.ad_id]
            if active_lim is not None:
                cand_sources.append(active_lim.limit_id)

            from metrics import resolve_unit_value_usd
            unit_val = resolve_unit_value_usd(request, ad_id, active_lim)

            for d in delivs_by_ad[ad_id]:
                out_map, excl_o = resolve_outcome_reports_as_of(
                    store.outcomes_by_delivery.get(d.delivery_id, []), request.as_of
                )
                if excl_o:
                    excluded_future.setdefault("outcome_reports", []).extend(excl_o)

                sec_rep, excl_s = resolve_secondary_report_as_of(
                    store.secondary_by_delivery.get(d.delivery_id, []),
                    request.secondary_metric,
                    request.as_of,
                )
                if excl_s:
                    excluded_future.setdefault("secondary_reports", []).extend(excl_s)

                de = evaluate_delivery(
                    delivery=d,
                    outcome_by_event=out_map,
                    secondary_report=sec_rep,
                    request=request,
                    unit_value_usd=unit_val,
                )
                deliv_evals.append(de)
                cand_sources.append(d.delivery_id)
                for fr in de.funnel_reports:
                    cand_sources.append(fr.report_id)
                if de.outcome_report is not None:
                    cand_sources.append(de.outcome_report.report_id)
                if de.secondary_report is not None:
                    cand_sources.append(de.secondary_report.report_id)

            (
                total_spend,
                total_outcomes,
                p_name,
                p_val,
                p_unit,
                p_status,
                sec_num,
                sec_den,
                sec_val,
                sec_status,
                meets,
                unit_val,
                net_val,
                nv_per_dollar,
                out_per_dollar,
            ) = pool_candidate_deliveries(
                ad=ad,
                scope=sc,
                delivery_evals=deliv_evals,
                request=request,
                active_limit=active_lim,
                future_limits=lim_res.future_effective_limits,
            )

            eff_cap = compute_effective_cap(
                scope=sc,
                candidate_limit_usd=active_lim.max_spend_usd if active_lim else None,
                remaining_capacity=active_lim.remaining_capacity if active_lim else None,
                budget_usd=request.budget_usd,
            )
            is_block = is_indivisible_block_limit(active_lim, request.question)
            block_price = active_lim.max_spend_usd if (is_block and active_lim is not None) else None
            proj_out = (
                project_block_outcomes(block_price, total_spend, total_outcomes)
                if (is_block and block_price is not None)
                else None
            )
            incentive = request.incentive_cost_usd or 0.0
            proj_nv = (
                round(proj_out * (unit_val - incentive) - block_price, 2)
                if (is_block and proj_out is not None and unit_val is not None and block_price is not None)
                else None
            )
            block_fits = (
                (block_price <= request.budget_usd + 1e-9 and (sc.max_spend_usd is None or block_price <= sc.max_spend_usd + 1e-9))
                if (is_block and block_price is not None)
                else None
            )

            sens = compute_sensitivity(
                spend_usd=total_spend,
                qualifying_outcomes=total_outcomes,
                sec_num=sec_num,
                sec_den=sec_den,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                unit_value_usd=unit_val,
                incentive_cost_usd=incentive,
            )

            exclusions: list[str] = []
            if sc.eligible != 1:
                exclusions.append("scope_ineligible")
            if ad.ad_source != "campaign":
                exclusions.append("peer_ad_not_fundable")
            if p_status != "confirmed":
                exclusions.append(f"primary_{p_status}")
            if sec_status != "confirmed":
                exclusions.append(f"secondary_{sec_status}")
            elif meets is False:
                exclusions.append("fails_secondary_limit")
            if eff_cap is not None and eff_cap <= 0:
                exclusions.append("zero_spend_cap_or_capacity")
            if min_outcomes_req is not None and (total_outcomes is None or total_outcomes < min_outcomes_req):
                exclusions.append(f"below_min_confirmed_outcomes_{min_outcomes_req}")

            is_fundable = len(exclusions) == 0
            pack_sources.extend(cand_sources)

            candidates.append(
                CandidateEvaluation(
                    ad=ad,
                    scope=sc,
                    deliveries=tuple(deliv_evals),
                    spend_usd=total_spend,
                    qualifying_outcomes=total_outcomes,
                    primary_name=p_name,
                    primary_value=p_val,
                    primary_unit=p_unit,
                    primary_status=p_status,
                    secondary_metric=request.secondary_metric,
                    secondary_value=sec_val,
                    secondary_numerator=sec_num,
                    secondary_denominator=sec_den,
                    secondary_status=sec_status,
                    secondary_operator=request.secondary_operator,
                    secondary_limit_pct=request.secondary_limit_pct,
                    meets_limit=meets,
                    unit_value_usd=unit_val,
                    incentive_cost_usd=incentive,
                    net_value_usd=net_val,
                    net_value_per_dollar=nv_per_dollar,
                    outcomes_per_dollar=out_per_dollar,
                    active_ad_limit=active_lim,
                    future_reported_limits=lim_res.future_effective_limits,
                    effective_max_spend_usd=eff_cap,
                    remaining_capacity=active_lim.remaining_capacity if active_lim else None,
                    is_indivisible_block=is_block,
                    block_price_usd=block_price,
                    projected_outcomes=proj_out,
                    projected_net_value_usd=proj_nv,
                    block_fits_budget=block_fits,
                    sensitivity=sens,
                    min_confirmed_outcomes_required=min_outcomes_req,
                    is_fundable=is_fundable,
                    exclusion_reasons=tuple(exclusions),
                    source_ids=tuple(dict.fromkeys(cand_sources)),
                )
            )

    ab_comparisons = _build_ab_comparisons(request, store, case_delivery_ids, excluded_future)
    for comp in ab_comparisons:
        pack_sources.extend(comp.source_ids)

    peer_benchmarks = _build_peer_benchmarks(request, store, peer_ads, excluded_future)
    for pb in peer_benchmarks:
        pack_sources.extend(pb.source_ids)

    for segs in video_segments_map.values():
        for seg in segs:
            pack_sources.append(seg.segment_report_id)

    candidates = _apply_placement_creative_filter(request, candidates, creative_cache=creative_cache)
    allocation_plan = solve_allocation(request, eligible_scopes, tuple(candidates))

    return CaseEvidencePack(
        request=request,
        brief=brief,
        eligible_scopes=eligible_scopes,
        ineligible_scopes=ineligible_scopes,
        campaign_ads=campaign_ads,
        peer_benchmarks=peer_benchmarks,
        candidates=tuple(candidates),
        ab_comparisons=ab_comparisons,
        video_segments=video_segments_map,
        allocation_plan=allocation_plan,
        excluded_future_records={k: tuple(sorted(set(v))) for k, v in excluded_future.items()},
        source_ids=tuple(dict.fromkeys(pack_sources)),
    )

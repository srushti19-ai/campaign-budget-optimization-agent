"""Strict output.csv schema validation and UTF-8 LF CSV writer."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from models import CaseEvidencePack


OUTPUT_CSV_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

ALLOWED_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


class OutputSchemaError(ValueError):
    """Raised when a generated decision record violates the challenge output contract."""


@dataclass(frozen=True)
class DecisionRecord:
    """Validated single row ready to serialize to output.csv."""

    case_id: str
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: float | int
    decision_metrics: list[dict[str, Any]]
    creative_recommendations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    evidence_refs: list[dict[str, Any]]
    rationale: str

    def to_csv_row(self) -> list[str]:
        unalloc: int | float = (
            int(self.unallocated_budget_usd)
            if float(self.unallocated_budget_usd) == int(float(self.unallocated_budget_usd))
            else round(float(self.unallocated_budget_usd), 2)
        )
        return [
            self.case_id,
            compact_json(self.allocations),
            str(unalloc),
            compact_json(self.decision_metrics),
            compact_json(self.creative_recommendations),
            compact_json(self.comparisons),
            compact_json(self.evidence_refs),
            " ".join(self.rationale.splitlines()).strip(),
        ]


def compact_json(obj: Any) -> str:
    """Serialize JSON compactly on a single line per SUBMISSION.md."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def validate_decision_record(
    record: DecisionRecord,
    pack: CaseEvidencePack,
) -> None:
    """Validate DecisionRecord against output_json.md and deterministic CaseEvidencePack constraints."""
    if record.case_id != pack.request.case_id:
        raise OutputSchemaError(f"case_id mismatch: {record.case_id} != {pack.request.case_id}")

    # 1. Allocations & budget reconciliation
    if not isinstance(record.allocations, list):
        raise OutputSchemaError("allocations_json must be a list.")

    cand_map = {(c.ad.ad_id, c.scope.scope_id): c for c in pack.candidates}
    scope_totals: dict[str, float] = {}
    total_alloc = 0.0

    for item in record.allocations:
        if not isinstance(item, dict):
            raise OutputSchemaError("Each allocation entry must be an object.")
        if "ad_variant_id" not in item or "scope" not in item or "allocation_usd" not in item:
            raise OutputSchemaError(f"Allocation missing required keys: {item}")
        sc_obj = item["scope"]
        if not isinstance(sc_obj, dict) or "scope_id" not in sc_obj:
            raise OutputSchemaError(f"Allocation scope must contain scope_id: {item}")

        key = (item["ad_variant_id"], sc_obj["scope_id"])
        amt = float(item["allocation_usd"])
        if amt <= 0:
            raise OutputSchemaError(f"Allocation amount must be positive: {item}")
        if key not in cand_map:
            raise OutputSchemaError(f"Allocated unknown candidate {key} in {record.case_id}")

        cand = cand_map[key]
        if not cand.is_fundable:
            raise OutputSchemaError(
                f"Allocated non-fundable candidate {key} ({cand.exclusion_reasons}) in {record.case_id}"
            )
        if cand.active_ad_limit is not None and cand.active_ad_limit.max_spend_usd is not None:
            if amt > cand.active_ad_limit.max_spend_usd + 1e-6:
                raise OutputSchemaError(
                    f"Allocation {amt} exceeds ad_limit {cand.active_ad_limit.max_spend_usd} for {key}"
                )
        scope_totals[key[1]] = scope_totals.get(key[1], 0.0) + amt
        total_alloc += amt

    for sid, tot in scope_totals.items():
        sc = next((s for s in pack.eligible_scopes if s.scope_id == sid), None)
        if sc is None:
            raise OutputSchemaError(f"Allocated to ineligible or missing scope {sid}")
        if sc.max_spend_usd is not None and tot > sc.max_spend_usd + 1e-6:
            raise OutputSchemaError(f"Scope {sid} total {tot} exceeds max_spend_usd {sc.max_spend_usd}")

    unalloc = float(record.unallocated_budget_usd)
    if unalloc < -1e-6:
        raise OutputSchemaError(f"Negative unallocated_budget_usd: {unalloc}")
    if abs((total_alloc + unalloc) - pack.request.budget_usd) > 1e-2:
        raise OutputSchemaError(
            f"Budget mismatch in {record.case_id}: {total_alloc} + {unalloc} != {pack.request.budget_usd}"
        )

    # 2. decision_metrics_json
    if not isinstance(record.decision_metrics, list):
        raise OutputSchemaError("decision_metrics_json must be a list.")
    for dm in record.decision_metrics:
        if not isinstance(dm, dict):
            raise OutputSchemaError("Each decision_metric entry must be an object.")
        for req_k in ("ad_variant_id", "scope", "primary", "secondary"):
            if req_k not in dm:
                raise OutputSchemaError(f"decision_metric missing {req_k}")
        p = dm["primary"]
        s = dm["secondary"]
        if p.get("status") not in ALLOWED_METRIC_STATUSES:
            raise OutputSchemaError(f"Invalid primary status: {p.get('status')}")
        if s.get("status") not in ALLOWED_METRIC_STATUSES:
            raise OutputSchemaError(f"Invalid secondary status: {s.get('status')}")
        if s.get("meets_limit") not in (True, False, None):
            raise OutputSchemaError(f"Invalid meets_limit: {s.get('meets_limit')}")

    # 3. creative_recommendations_json
    if not isinstance(record.creative_recommendations, list):
        raise OutputSchemaError("creative_recommendations_json must be a list.")
    allowed_sources = set(pack.source_ids)
    valid_ad_ids = (
        {c.ad.ad_id for c in pack.candidates}
        | {a.ad_id for a in pack.campaign_ads}
        | {pb.ad.ad_id for pb in pack.peer_benchmarks}
    )
    for cr in record.creative_recommendations:
        if not isinstance(cr, dict):
            raise OutputSchemaError("Each creative recommendation must be an object.")
        for req_k in ("ad_variant_id", "element", "proposed_change"):
            if req_k not in cr:
                raise OutputSchemaError(f"creative_recommendation missing {req_k}")
        ad_vid = cr.get("ad_variant_id")
        if ad_vid is not None and ad_vid not in valid_ad_ids:
            raise OutputSchemaError(f"Fabricated ad_variant_id in creative_recommendations_json: {ad_vid}")
        src_id = cr.get("source_id")
        if src_id is not None and src_id not in allowed_sources:
            raise OutputSchemaError(f"Fabricated source_id in creative_recommendations_json: {src_id}")

    # 4. comparisons_json
    if not isinstance(record.comparisons, list):
        raise OutputSchemaError("comparisons_json must be a list.")
    expected_ab = {comp.comparison_id: comp for comp in pack.ab_comparisons}
    for cp in record.comparisons:
        if not isinstance(cp, dict):
            raise OutputSchemaError("Each comparison entry must be an object.")
        st = cp.get("status")
        if st not in ("analyzed", "proposed"):
            raise OutputSchemaError(f"Invalid comparison status: {st}")
        for list_k in ("arms", "varied", "held_fixed"):
            if not isinstance(cp.get(list_k), list) or not all(isinstance(x, str) for x in cp[list_k]):
                raise OutputSchemaError(f"Comparison {list_k} must be list[str]")
        if st == "analyzed":
            cid = cp.get("comparison_id")
            if cid not in expected_ab:
                raise OutputSchemaError(f"Invented/unknown comparison_id in analyzed comparison: {cid}")
            expected_arms = [a.arm_id for a in expected_ab[cid].arms]
            if cp.get("arms") != expected_arms:
                raise OutputSchemaError(f"Altered arms for {cid}: {cp.get('arms')} != {expected_arms}")
            if not cp.get("finding"):
                raise OutputSchemaError("Analyzed comparison requires finding.")
        if st == "proposed":
            if cp.get("comparison_id") is not None:
                raise OutputSchemaError("Proposed comparison must have comparison_id: null.")
            if not cp.get("decision_rule"):
                raise OutputSchemaError("Proposed comparison requires decision_rule.")

    # 5. evidence_refs_json
    if not isinstance(record.evidence_refs, list) or not record.evidence_refs:
        raise OutputSchemaError("evidence_refs_json must be a non-empty list.")
    for er in record.evidence_refs:
        if not isinstance(er, dict) or not er.get("source_id") or not er.get("detail"):
            raise OutputSchemaError(f"Invalid evidence_ref: {er}")
        if er["source_id"] not in allowed_sources:
            raise OutputSchemaError(f"Hallucinated/non-evidence source_id: {er['source_id']}")

    # 6. rationale
    if not isinstance(record.rationale, str) or not record.rationale.strip():
        raise OutputSchemaError("rationale must be a non-empty string.")


def write_output_csv(records: Sequence[DecisionRecord], output_path: Path) -> None:
    """Write validated DecisionRecords to CSV with UTF-8 encoding and LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(OUTPUT_CSV_HEADER)
        for rec in records:
            writer.writerow(rec.to_csv_row())

"""Phase 3 AI Reasoning Agent integrating evidence packs, creative metadata, and strict constraint guards."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from creative_analyzer import AdCreativeProfile
from llm_provider import (
    DeterministicFallbackProvider,
    LLMReasoningProvider,
    LLMUsage,
    PaidAPIDisabledError,
)
from models import ABArmSummary, ABComparisonEvidence, CandidateEvaluation, CaseEvidencePack
from request_analyzer import RequestAnalysis, analyze_request
from schema_validator import DecisionRecord, validate_decision_record


SYSTEM_PROMPT = (
    "You are a senior marketing analytics reasoning assistant. Given a pre-verified CaseEvidencePack "
    "(campaign brief, eligible/ineligible scopes, candidate spend/outcomes/sensitivity/limits, local visual/OCR/video evidence, "
    "A/B comparisons, peer benchmarks, and deterministic test feasibility math), return strict JSON with keys: "
    "creative_recommendations_json, comparisons_json, evidence_refs_json, rationale. "
    "Ground every claim in the provided evidence: explain campaign comparisons, creative/video improvements, "
    "A/B test feasibility/interpretation, and pending or missing evidence honestly. "
    "Never alter allocations, spend caps, or metric values, and never invent source_ids or entity IDs."
)

_ENTITY_ID_RE = re.compile(
    r"\b(?:case|scope|ad|delivery|ab-test|video-segment|ad-limit|outcome-report|secondary-report)_\d+\b",
    re.IGNORECASE,
)


def _contains_unverified_entity_ids(obj: Any, valid_ids: set[str]) -> bool:
    """Return True if any canonical entity ID inside obj is absent from valid_ids."""
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    for match in _ENTITY_ID_RE.findall(text):
        if match.lower() not in valid_ids:
            return True
    return False


@dataclass(frozen=True)
class AgentDecisionTrace:
    """Full auditable execution trace for one request (saved for Phase 4 evaluator & usage_report)."""

    case_id: str
    campaign_id: str
    as_of: str
    timestamp_utc: str
    provider: str
    model: str
    usage: LLMUsage
    retrieved_source_ids: tuple[str, ...]
    excluded_future_records: dict[str, tuple[str, ...]]
    deterministic_allocations: list[dict[str, Any]]
    deterministic_unallocated_usd: float
    llm_override_prevented: bool
    validation_passed: bool
    decision_row: dict[str, Any]
    requested_provider: str = ""
    requested_model: str = ""
    fallback_used: bool = False
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _num_or_int(val: Optional[float]) -> Optional[int | float]:
    if val is None:
        return None
    if float(val) == int(float(val)):
        return int(float(val))
    return round(float(val), 2)


def build_decision_metrics(pack: CaseEvidencePack) -> list[dict[str, Any]]:
    """Build deterministic decision_metrics_json matching output_json.md."""
    metrics_out: list[dict[str, Any]] = []
    # Include all campaign-ad candidates (skip peer ads here unless no campaign ads exist)
    cands = [c for c in pack.candidates if c.ad.ad_source == "campaign"]
    if not cands:
        cands = list(pack.candidates)

    for c in cands:
        sec_obj: dict[str, Any] = {
            "name": c.secondary_metric,
            "value": c.secondary_value,
            "unit": "percent",
            "status": c.secondary_status,
            "operator": c.secondary_operator,
            "limit": _num_or_int(c.secondary_limit_pct),
            "meets_limit": c.meets_limit,
        }
        if c.secondary_numerator is not None:
            sec_obj["numerator"] = c.secondary_numerator
        if c.secondary_denominator is not None:
            sec_obj["denominator"] = c.secondary_denominator

        entry: dict[str, Any] = {
            "ad_variant_id": c.ad.ad_id,
            "scope": {"scope_id": c.scope.scope_id},
            "spend_usd": _num_or_int(c.spend_usd),
            "qualifying_outcomes": c.qualifying_outcomes,
            "primary": {
                "name": c.primary_name,
                "value": c.primary_value,
                "unit": c.primary_unit,
                "status": c.primary_status,
            },
            "secondary": sec_obj,
        }
        metrics_out.append(entry)
    return metrics_out


def _build_analyzed_comparisons(pack: CaseEvidencePack) -> list[dict[str, Any]]:
    """Synthesize deterministic findings for completed A/B comparisons visible by as_of."""
    out: list[dict[str, Any]] = []
    for comp in pack.ab_comparisons:
        arms_labels = [a.arm_id for a in comp.arms]
        changed_texts = " ".join(txt for a in comp.arms for txt in a.changed_elements)
        held_texts = " ".join(txt for a in comp.arms for txt in a.held_fixed_notes)

        varied = _summarize_varied(changed_texts)
        held_fixed = _summarize_held_fixed(held_texts)

        arm_parts: list[str] = []
        for a in comp.arms:
            p_str = (
                f"${a.primary_value} {pack.request.objective}"
                if pack.request.objective in ("cost_per_outcome", "net_value") and a.primary_value is not None
                else (f"{a.primary_value} outcomes" if a.primary_value is not None else a.primary_status)
            )
            if a.secondary_value is not None and a.secondary_numerator is not None and a.secondary_denominator is not None:
                s_str = f"{a.secondary_value}% ({a.secondary_numerator}/{a.secondary_denominator}, meets_limit={a.meets_limit})"
            else:
                s_str = f"secondary {a.secondary_status}"
            d_note = f" across {', '.join(a.delivery_ids)}" if len(a.delivery_ids) > 1 else ""
            arm_parts.append(
                f"{a.arm_id} ({'/'.join(a.ad_ids)}{d_note}, ${a.spend_usd} spend, {a.qualifying_outcomes} outcomes): {p_str}, {s_str}"
            )

        confounded = len(varied) > 1 or ("both" in changed_texts.lower() and "changed" in changed_texts.lower())
        conf_note = " Multiple elements varied simultaneously, so individual creative elements are not isolated." if confounded else ""
        out.append(
            {
                "status": "analyzed",
                "comparison_id": comp.comparison_id,
                "arms": arms_labels,
                "varied": varied,
                "held_fixed": held_fixed,
                "finding": "; ".join(arm_parts) + "." + conf_note,
            }
        )
    return out


def _summarize_varied(text: str) -> list[str]:
    tl = text.lower()
    items: list[str] = []
    if "video to text" in tl or "text only" in tl:
        items.append("video attached versus text only")
    if "cup composition" in tl or "cup count" in tl:
        items.append("cup composition")
    if "flavor" in tl:
        items.append("featured flavor")
    if "english to marathi" in tl or "language" in tl:
        items.append("ad copy language")
    if "sentence" in tl or "caption" in tl or "opening" in tl:
        items.append("copy/opening wording")
    return items or ["tested creative variant difference"]


def _summarize_held_fixed(text: str) -> list[str]:
    tl = text.lower()
    candidates = [
        ("audience", "audience"),
        ("placement", "placement"),
        ("platform", "platform"),
        ("caption", "caption"),
        ("copy", "copy"),
        ("cta", "CTA"),
        ("offer", "offer"),
        ("spend", "spend"),
        ("delivery dates", "delivery dates"),
        ("media", "media asset"),
    ]
    found = [label for kw, label in candidates if kw in tl]
    return found or ["audience", "placement", "spend"]


def _best_video_segment_for_case(pack: CaseEvidencePack) -> Optional[tuple[str, Any, str]]:
    """Find highest-CTA-rate video segment (and associated ad_id) across case deliveries."""
    best: Optional[tuple[float, str, Any, str]] = None
    for c in pack.candidates:
        for de in c.deliveries:
            segs = pack.video_segments.get(de.delivery.delivery_id, ())
            for seg in segs:
                rate = seg.cta_clicks_per_100_starts or 0.0
                if best is None or rate > best[0]:
                    best = (rate, c.ad.ad_id, seg, de.delivery.delivery_id)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _build_default_creative_and_proposed_test(
    pack: CaseEvidencePack,
    analysis: RequestAnalysis,
    creative_profiles: dict[str, AdCreativeProfile],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic creative recommendations and proposed A/B tests when requested."""
    creative_recs: list[dict[str, Any]] = []
    proposed_comps: list[dict[str, Any]] = []

    target_ad_id: Optional[str] = None
    if pack.allocation_plan.allocations:
        target_ad_id = pack.allocation_plan.allocations[0].ad_variant_id
    elif analysis.mentioned_ad_ids:
        target_ad_id = analysis.mentioned_ad_ids[0]
    elif pack.campaign_ads:
        target_ad_id = pack.campaign_ads[0].ad_id

    best_seg = _best_video_segment_for_case(pack)
    if analysis.asks_for_creative_rec or analysis.asks_for_test_proposal:
        if best_seg is not None and analysis.asks_about_video_segment:
            seg_ad_id, seg, _ = best_seg
            target_ad_id = seg_ad_id
            rate = seg.cta_clicks_per_100_starts
            creative_recs.append(
                {
                    "ad_variant_id": seg_ad_id,
                    "element": "video opening",
                    "reference": seg.timestamp_range,
                    "proposed_change": (
                        f"Test opening with the high-engagement segment at {seg.timestamp_range} "
                        f"while holding copy, CTA, and audience fixed."
                    ),
                    "reason": (
                        f"Segment {seg.timestamp_range} achieved {seg.cta_clicks} CTA clicks across "
                        f"{seg.playbacks_at_start} starts ({rate} per 100)."
                    ),
                    "source_id": seg.segment_report_id,
                }
            )
        elif target_ad_id is not None:
            prof = creative_profiles.get(target_ad_id)
            media_note = ""
            ref_parts: list[str] = []
            if prof and prof.media_records:
                r0 = prof.media_records[0]
                orient = r0.quality_metrics.get("orientation", "")
                qlabel = r0.quality_metrics.get("quality_label", "")
                detail_bits = [b for b in (r0.media_type, f"{r0.width}x{r0.height}" if r0.width and r0.height else "", orient, qlabel) if b]
                media_note = f" ({', '.join(detail_bits)})" if detail_bits else ""
                if r0.ocr_text:
                    ref_parts.append(f"OCR: {r0.ocr_text[:100]}")
                if r0.spatial_regions.get("bottom_25_pct_ocr"):
                    ref_parts.append(f"bottom-25% OCR: {r0.spatial_regions['bottom_25_pct_ocr'][:80]}")
                scene_cuts = r0.quality_metrics.get("scene_change_timestamps_sec")
                if scene_cuts:
                    ref_parts.append(f"scene cuts at {scene_cuts}s")
            if prof and prof.ad_copy:
                ref_parts.insert(0, f"Copy: {prof.ad_copy[:100]}")
            copy_ref = "; ".join(ref_parts) if ref_parts else "Current ad copy"
            creative_recs.append(
                {
                    "ad_variant_id": target_ad_id,
                    "element": "primary copy / creative framing",
                    "reference": copy_ref,
                    "proposed_change": (
                        f"Test a single controlled creative/copy revision on {target_ad_id}{media_note} "
                        f"holding audience, placement, offer, and arm budget fixed."
                    ),
                    "source_id": target_ad_id,
                }
            )

    if analysis.asks_for_test_proposal or analysis.primary_test_option is not None:
        sec_rule = (
            f"{pack.request.secondary_metric} stays {pack.request.secondary_operator} "
            f"{_num_or_int(pack.request.secondary_limit_pct)}%"
        )
        prop: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [
                f"Control: current {target_ad_id or 'incumbent'} creative",
                f"Treatment: {target_ad_id or 'incumbent'} with single isolated edit",
            ],
            "varied": [creative_recs[0]["element"] if creative_recs else "single creative element"],
            "held_fixed": ["eligible audience", "placement", "offer", "CTA", "spend per arm"],
            "decision_rule": (
                f"Switch to treatment only if {pack.request.objective} improves and {sec_rule} after both arms settle."
            ),
        }
        opt = analysis.primary_test_option
        if opt is not None:
            prop["estimated_cost_usd"] = _num_or_int(opt.estimated_cost_usd)
            prop["available_for_test_usd"] = _num_or_int(opt.available_for_test_usd)
            prop["fits_budget"] = opt.fits_budget
            if opt.fits_deadline is not None:
                prop["fits_deadline"] = opt.fits_deadline
        proposed_comps.append(prop)

    return creative_recs, proposed_comps


def _build_deterministic_evidence_refs(pack: CaseEvidencePack, analysis: RequestAnalysis) -> list[dict[str, Any]]:
    """Construct verified evidence_refs_json citing only source_ids inside pack.source_ids."""
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_ref(sid: str, detail: str) -> None:
        if sid in seen or sid not in pack.source_ids:
            return
        seen.add(sid)
        refs.append({"source_id": sid, "detail": detail})

    add_ref(
        pack.request.case_id,
        f"Objective {pack.request.objective}, budget ${_num_or_int(pack.request.budget_usd)}, "
        f"cutoff {pack.request.as_of}, secondary {pack.request.secondary_metric} "
        f"{pack.request.secondary_operator} {_num_or_int(pack.request.secondary_limit_pct)}%.",
    )

    for sc in pack.eligible_scopes:
        add_ref(
            sc.scope_id,
            f"Eligible scope in {sc.region or sc.country} ({sc.channel}); spend cap "
            f"{'$' + str(_num_or_int(sc.max_spend_usd)) if sc.max_spend_usd is not None else 'none'}.",
        )

    for sc in pack.ineligible_scopes[:2]:
        add_ref(sc.scope_id, f"Ineligible scope in {sc.region or sc.country} (eligible={sc.eligible}).")

    # Funded allocations first, then key candidates
    funded_keys = {(a.ad_variant_id, a.scope_id) for a in pack.allocation_plan.allocations}
    ordered_cands = sorted(
        pack.candidates,
        key=lambda c: (0 if (c.ad.ad_id, c.scope.scope_id) in funded_keys else 1, c.scope.scope_id, c.ad.ad_id),
    )

    for c in ordered_cands:
        if c.active_ad_limit is not None:
            add_ref(
                c.active_ad_limit.limit_id,
                f"Active limit for {c.ad.ad_id} in {c.scope.scope_id}: max_spend_usd="
                f"{_num_or_int(c.active_ad_limit.max_spend_usd)}, remaining_capacity={c.active_ad_limit.remaining_capacity}.",
            )
        for de in c.deliveries:
            if (c.ad.ad_id, c.scope.scope_id) in funded_keys or len(refs) < 18:
                add_ref(
                    de.delivery.delivery_id,
                    f"{c.ad.ad_id} ran in {c.scope.region or c.scope.country} on {de.delivery.delivery_date}, "
                    f"spending ${_num_or_int(de.delivery.spend_usd)}.",
                )
            if de.outcome_report is not None:
                add_ref(
                    de.outcome_report.report_id,
                    f"{c.scope.region or c.scope.country} outcome report for {c.ad.ad_id}: "
                    f"count={de.outcome_report.count} ({de.outcome_report.event}).",
                )
            if de.secondary_report is not None:
                sr = de.secondary_report
                if sr.numerator is None:
                    det = f"{sr.metric} is pending (settles {sr.settles_on})."
                else:
                    det = f"{sr.metric} was {sr.numerator} of {sr.denominator} over {sr.window_days} days."
                add_ref(sr.report_id, det)

    for comp in pack.ab_comparisons:
        add_ref(comp.comparison_id, f"Completed A/B comparison reported on {comp.reported_on}.")

    best_seg = _best_video_segment_for_case(pack)
    if best_seg is not None:
        _, seg, did = best_seg
        add_ref(
            seg.segment_report_id,
            f"Video segment {seg.timestamp_range} in {did}: {seg.cta_clicks} CTA clicks from {seg.playbacks_at_start} starts.",
        )

    if analysis.asks_about_peer_benchmark:
        for pb in pack.peer_benchmarks:
            add_ref(pb.ad.ad_id, f"Peer creative ({pb.ad.brand}) examined for benchmark context only.")
            for de in pb.deliveries[:1]:
                add_ref(de.delivery.delivery_id, f"Peer delivery in separate flight/offer context.")

    return refs


def _build_default_rationale(pack: CaseEvidencePack, analysis: RequestAnalysis) -> str:
    """Build concise, transparent rationale covering decision, limits, insufficient evidence, and budget."""
    plan = pack.allocation_plan
    if not plan.allocations:
        pending_cnt = sum(
            1 for c in pack.candidates
            if c.scope.eligible == 1 and (c.secondary_status == "pending" or c.primary_status == "pending")
        )
        fail_cnt = sum(1 for c in pack.candidates if c.scope.eligible == 1 and c.meets_limit is False)
        return (
            f"Leave ${ _num_or_int(plan.unallocated_budget_usd) } unallocated as of {pack.request.as_of}. "
            f"No eligible candidate satisfies both confirmed {pack.request.objective} evidence and the "
            f"{pack.request.secondary_metric} {pack.request.secondary_operator} "
            f"{_num_or_int(pack.request.secondary_limit_pct)}% limit "
            f"({fail_cnt} failed guardrail, {pending_cnt} pending settlement)."
        )

    parts: list[str] = []
    alloc_strs = [
        f"fund {a.ad_variant_id} in {a.scope_id} (${_num_or_int(a.allocation_usd)})"
        for a in plan.allocations
    ]
    parts.append(
        f"Based on evidence settled by {pack.request.as_of}, " + ", ".join(alloc_strs) + "."
    )
    if plan.unallocated_budget_usd > 0:
        parts.append(
            f"${_num_or_int(plan.unallocated_budget_usd)} remains unallocated due to scope/ad caps or unconfirmed alternatives."
        )
    pending_cands = [
        f"{c.ad.ad_id} ({c.scope.scope_id})"
        for c in pack.candidates
        if c.scope.eligible == 1 and (c.secondary_status == "pending" or c.primary_status == "pending")
    ]
    if pending_cands:
        parts.append(f"Pending reports ({', '.join(pending_cands[:3])}) cannot be funded before settlement.")
    if analysis.primary_test_option is not None:
        opt = analysis.primary_test_option
        parts.append(
            f"Proposed test costs ${_num_or_int(opt.estimated_cost_usd)} vs "
            f"${_num_or_int(opt.available_for_test_usd)} remaining (fits_budget={opt.fits_budget})."
        )
    return " ".join(parts)


def build_prompt_payload(
    pack: CaseEvidencePack,
    analysis: RequestAnalysis,
    creative_profiles: dict[str, AdCreativeProfile],
) -> dict[str, Any]:
    """Assemble compact structured payload combining Phase 1 evidence & Phase 2 creative profiles."""
    case_ad_ids = {c.ad.ad_id for c in pack.candidates} | {a.ad_id for a in pack.campaign_ads}
    creative_summary = {
        ad_id: {
            "brand": prof.brand,
            "ad_source": prof.ad_source,
            "ad_copy": prof.ad_copy,
            "cta": prof.cta,
            "is_text_only": prof.is_text_only,
            "media": [
                {
                    "media_path": m.media_path,
                    "media_type": m.media_type,
                    "width": m.width,
                    "height": m.height,
                    "duration_sec": m.duration_sec,
                    "analysis_source": m.analysis_source,
                    "visual_summary": m.visual_summary,
                    "ocr_text": m.ocr_text,
                    "ocr_status": m.ocr_status,
                    "spatial_regions": m.spatial_regions,
                    "quality_metrics": m.quality_metrics,
                    "video_scenes": [
                        {
                            "timestamp_sec": s.get("timestamp_sec"),
                            "is_scene_change": s.get("is_scene_change"),
                            "ocr_text": s.get("ocr_text", ""),
                        }
                        for s in m.video_scenes[:8]
                    ],
                    "creative_tags": list(m.creative_tags),
                }
                for m in prof.media_records
            ],
        }
        for ad_id, prof in creative_profiles.items()
        if ad_id in case_ad_ids or any(pb.ad.ad_id == ad_id for pb in pack.peer_benchmarks)
    }

    analyzed_comps = _build_analyzed_comparisons(pack)
    default_creative_recs, default_proposed_comps = _build_default_creative_and_proposed_test(
        pack, analysis, creative_profiles
    )
    default_refs = _build_deterministic_evidence_refs(pack, analysis)
    default_rationale = _build_default_rationale(pack, analysis)

    candidates_summary = [
        {
            "ad_variant_id": c.ad.ad_id,
            "ad_source": c.ad.ad_source,
            "scope_id": c.scope.scope_id,
            "region": c.scope.region or c.scope.country,
            "eligible": c.scope.eligible == 1,
            "spend_usd": _num_or_int(c.spend_usd),
            "qualifying_outcomes": c.qualifying_outcomes,
            "primary": {"name": c.primary_name, "value": c.primary_value, "unit": c.primary_unit, "status": c.primary_status},
            "secondary": {
                "name": c.secondary_metric,
                "value": c.secondary_value,
                "numerator": c.secondary_numerator,
                "denominator": c.secondary_denominator,
                "status": c.secondary_status,
                "operator": c.secondary_operator,
                "limit_pct": _num_or_int(c.secondary_limit_pct),
                "meets_limit": c.meets_limit,
            },
            "active_limit": (
                {
                    "limit_id": c.active_ad_limit.limit_id,
                    "max_spend_usd": _num_or_int(c.active_ad_limit.max_spend_usd),
                    "remaining_capacity": c.active_ad_limit.remaining_capacity,
                    "reason": c.active_ad_limit.reason,
                }
                if c.active_ad_limit
                else None
            ),
            "sensitivity": asdict(c.sensitivity),
            "is_fundable": c.is_fundable,
            "exclusion_reasons": list(c.exclusion_reasons),
        }
        for c in pack.candidates
    ]

    video_seg_summary = [
        {
            "segment_report_id": seg.segment_report_id,
            "delivery_id": seg.delivery_id,
            "timestamp_range": seg.timestamp_range,
            "playbacks_at_start": seg.playbacks_at_start,
            "playbacks_at_end": seg.playbacks_at_end,
            "cta_clicks": seg.cta_clicks,
            "cta_clicks_per_100_starts": seg.cta_clicks_per_100_starts,
        }
        for segs in pack.video_segments.values()
        for seg in segs
    ]

    peer_summary = [
        {
            "ad_id": pb.ad.ad_id,
            "brand": pb.ad.brand,
            "ad_copy": pb.ad.ad_copy,
            "cta": pb.ad.cta,
            "deliveries": [
                {
                    "delivery_id": de.delivery.delivery_id,
                    "delivery_date": de.delivery.delivery_date,
                    "spend_usd": _num_or_int(de.delivery.spend_usd),
                    "qualifying_outcomes": de.qualifying_outcomes,
                    "primary_value": de.primary_value,
                    "secondary_value": de.secondary_value,
                }
                for de in pb.deliveries
            ],
        }
        for pb in pack.peer_benchmarks
    ]

    return {
        "case_id": pack.request.case_id,
        "campaign_id": pack.request.campaign_id,
        "campaign_brief": {
            "title": pack.brief.title,
            "about": pack.brief.about,
            "qualifying_outcome": pack.brief.qualifying_outcome_text,
            "decision_deadline_rule": pack.brief.decision_deadline_text,
        },
        "question": pack.request.question,
        "as_of": pack.request.as_of,
        "objective": pack.request.objective,
        "budget_usd": pack.request.budget_usd,
        "eligible_scopes": [
            {"scope_id": s.scope_id, "region": s.region or s.country, "channel": s.channel, "max_spend_usd": _num_or_int(s.max_spend_usd)}
            for s in pack.eligible_scopes
        ],
        "ineligible_scopes": [
            {"scope_id": s.scope_id, "region": s.region or s.country, "channel": s.channel, "eligible": s.eligible}
            for s in pack.ineligible_scopes
        ],
        "candidates": candidates_summary,
        "locked_allocations": [a.to_output_dict() for a in pack.allocation_plan.allocations],
        "locked_unallocated_budget_usd": pack.allocation_plan.unallocated_budget_usd,
        "locked_decision_metrics": build_decision_metrics(pack),
        "creatives": creative_summary,
        "video_segments": video_seg_summary,
        "peer_benchmarks": peer_summary,
        "ab_comparisons": analyzed_comps,
        "test_feasibility": asdict(analysis.primary_test_option) if analysis.primary_test_option else None,
        "excluded_future_records": {k: list(v) for k, v in pack.excluded_future_records.items()},
        "allowed_source_ids": list(pack.source_ids),
        "default_creative_recommendations": default_creative_recs,
        "default_comparisons": analyzed_comps + default_proposed_comps,
        "default_evidence_refs": default_refs,
        "default_rationale": default_rationale,
    }


def build_llm_evidence_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Return retrieved-evidence view for external LLMs without pre-baked default prose."""
    return {k: v for k, v in payload.items() if not k.startswith("default_")}


def _default_synthesizer(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "creative_recommendations_json": payload["default_creative_recommendations"],
        "comparisons_json": payload["default_comparisons"],
        "evidence_refs_json": payload["default_evidence_refs"],
        "rationale": payload["default_rationale"],
    }


class CampaignReasoningAgent:
    """Orchestrates evidence retrieval, creative integration, provider reasoning, and validation."""

    def __init__(
        self,
        provider: Optional[LLMReasoningProvider] = None,
        fallback_provider: Optional[LLMReasoningProvider] = None,
        allow_fallback: bool = True,
    ) -> None:
        self.fallback_provider: LLMReasoningProvider = fallback_provider or DeterministicFallbackProvider(
            synthesizer=_default_synthesizer
        )
        self.provider: LLMReasoningProvider = provider or self.fallback_provider
        self.allow_fallback: bool = allow_fallback

    def decide_case(
        self,
        pack: CaseEvidencePack,
        creative_profiles: dict[str, AdCreativeProfile],
    ) -> tuple[DecisionRecord, AgentDecisionTrace]:
        """Produce a schema-validated DecisionRecord and full audit trace for one request."""
        analysis = analyze_request(pack)
        payload = build_prompt_payload(pack, analysis, creative_profiles)

        is_deterministic_provider = isinstance(self.provider, DeterministicFallbackProvider)
        requested_provider = self.provider.provider_name
        requested_model = self.provider.model_name
        fallback_used = False
        fallback_reason: Optional[str] = None

        prompt_payload = payload if is_deterministic_provider else build_llm_evidence_view(payload)
        try:
            raw_out, usage = self.provider.generate_structured(prompt_payload, system_prompt=SYSTEM_PROMPT)
        except PaidAPIDisabledError:
            raise
        except Exception as exc:
            if not self.allow_fallback or is_deterministic_provider:
                raise
            fallback_used = True
            fallback_reason = f"{type(exc).__name__}: {exc}"
            raw_out, usage = self.fallback_provider.generate_structured(payload, system_prompt=SYSTEM_PROMPT)

        # Deterministic locks: never allow LLM output to alter allocations or decision_metrics
        locked_allocs = payload["locked_allocations"]
        locked_unalloc = payload["locked_unallocated_budget_usd"]
        locked_metrics = payload["locked_decision_metrics"]

        override_prevented = False
        if "allocations_json" in raw_out and raw_out["allocations_json"] != locked_allocs:
            override_prevented = True
        if "unallocated_budget_usd" in raw_out and raw_out["unallocated_budget_usd"] != locked_unalloc:
            override_prevented = True
        if "decision_metrics_json" in raw_out and raw_out["decision_metrics_json"] != locked_metrics:
            override_prevented = True

        # Sanitize evidence_refs against allowed source_ids (prevent hallucinated citations)
        allowed = set(pack.source_ids)
        raw_refs = raw_out.get("evidence_refs_json")
        if isinstance(raw_refs, list):
            valid_refs = [
                {"source_id": str(r["source_id"]), "detail": str(r["detail"])}
                for r in raw_refs
                if isinstance(r, dict)
                and r.get("source_id") in allowed
                and str(r.get("detail", "")).strip()
            ]
            if len(valid_refs) != len(raw_refs):
                override_prevented = True
        else:
            valid_refs = []
        if not valid_refs:
            valid_refs = payload["default_evidence_refs"]

        # Valid ID set for guarding against hallucinated IDs in free text / structured proposals
        valid_ad_ids = (
            {c.ad.ad_id for c in pack.candidates}
            | {a.ad_id for a in pack.campaign_ads}
            | {pb.ad.ad_id for pb in pack.peer_benchmarks}
        )
        valid_prose_ids_lower = {
            x.lower()
            for x in (
                allowed
                | valid_ad_ids
                | {pack.request.case_id}
                | {s.scope_id for s in pack.eligible_scopes}
                | {s.scope_id for s in pack.ineligible_scopes}
            )
        }

        # Sanitize comparisons: lock deterministic analyzed comparisons, keep valid proposed ones
        det_analyzed = payload["ab_comparisons"]
        raw_comps = raw_out.get("comparisons_json")
        if isinstance(raw_comps, list) and self._comparisons_structurally_valid(raw_comps):
            raw_analyzed = [c for c in raw_comps if c.get("status") == "analyzed"]
            raw_proposed = [c for c in raw_comps if c.get("status") == "proposed"]
            if raw_analyzed != det_analyzed:
                override_prevented = True
            filtered_proposed = []
            for cp in raw_proposed:
                if not is_deterministic_provider and not fallback_used and _contains_unverified_entity_ids(cp, valid_prose_ids_lower):
                    override_prevented = True
                    continue
                filtered_proposed.append(cp)
            comparisons = list(det_analyzed) + filtered_proposed
            if not filtered_proposed and raw_proposed and payload["default_comparisons"]:
                # Restore deterministic proposed option if LLM proposed was rejected
                comparisons = list(det_analyzed) + [
                    c for c in payload["default_comparisons"] if c.get("status") == "proposed"
                ]
        else:
            comparisons = payload["default_comparisons"]
            if raw_comps is not None:
                override_prevented = True

        # Enforce deterministic test cost/deadline fields on proposed comparisons if parsed
        if analysis.primary_test_option is not None:
            opt = analysis.primary_test_option
            for cp in comparisons:
                if cp.get("status") == "proposed":
                    cp["estimated_cost_usd"] = _num_or_int(opt.estimated_cost_usd)
                    cp["available_for_test_usd"] = _num_or_int(opt.available_for_test_usd)
                    cp["fits_budget"] = opt.fits_budget
                    if opt.fits_deadline is not None:
                        cp["fits_deadline"] = opt.fits_deadline

        # Sanitize creative_recommendations against verified case ad_ids and source_ids
        raw_creative = raw_out.get("creative_recommendations_json")
        if isinstance(raw_creative, list) and self._creative_structurally_valid(raw_creative):
            creative_recs = []
            for cr in raw_creative:
                ad_vid = cr.get("ad_variant_id")
                src_id = cr.get("source_id")
                if ad_vid is not None and ad_vid not in valid_ad_ids:
                    override_prevented = True
                    continue
                if src_id is not None and src_id not in allowed:
                    override_prevented = True
                    continue
                if not is_deterministic_provider and not fallback_used and _contains_unverified_entity_ids(cr, valid_prose_ids_lower):
                    override_prevented = True
                    continue
                creative_recs.append(cr)
            if not creative_recs and payload["default_creative_recommendations"]:
                creative_recs = payload["default_creative_recommendations"]
        else:
            creative_recs = payload["default_creative_recommendations"]
            if raw_creative is not None:
                override_prevented = True

        rationale = str(raw_out.get("rationale") or "").strip()
        if not rationale:
            rationale = payload["default_rationale"]
        elif not is_deterministic_provider and not fallback_used and _contains_unverified_entity_ids(rationale, valid_prose_ids_lower):
            override_prevented = True
            rationale = payload["default_rationale"]

        record = DecisionRecord(
            case_id=pack.request.case_id,
            allocations=locked_allocs,
            unallocated_budget_usd=locked_unalloc,
            decision_metrics=locked_metrics,
            creative_recommendations=creative_recs,
            comparisons=comparisons,
            evidence_refs=valid_refs,
            rationale=rationale,
        )
        validate_decision_record(record, pack)

        trace = AgentDecisionTrace(
            case_id=pack.request.case_id,
            campaign_id=pack.request.campaign_id,
            as_of=pack.request.as_of,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            provider=usage.provider,
            model=usage.model,
            usage=usage,
            retrieved_source_ids=pack.source_ids,
            excluded_future_records=pack.excluded_future_records,
            deterministic_allocations=locked_allocs,
            deterministic_unallocated_usd=locked_unalloc,
            llm_override_prevented=override_prevented,
            validation_passed=True,
            requested_provider=requested_provider,
            requested_model=requested_model,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            decision_row={
                "case_id": record.case_id,
                "allocations_json": record.allocations,
                "unallocated_budget_usd": record.unallocated_budget_usd,
                "decision_metrics_json": record.decision_metrics,
                "creative_recommendations_json": record.creative_recommendations,
                "comparisons_json": record.comparisons,
                "evidence_refs_json": record.evidence_refs,
                "rationale": record.rationale,
            },
        )
        return record, trace

    @staticmethod
    def _comparisons_structurally_valid(comps: list[Any]) -> bool:
        for cp in comps:
            if not isinstance(cp, dict) or cp.get("status") not in ("analyzed", "proposed"):
                return False
            for k in ("arms", "varied", "held_fixed"):
                if not isinstance(cp.get(k), list) or not all(isinstance(x, str) for x in cp[k]):
                    return False
            if cp["status"] == "analyzed" and not cp.get("finding"):
                return False
            if cp["status"] == "proposed" and (cp.get("comparison_id") is not None or not cp.get("decision_rule")):
                return False
        return True

    @staticmethod
    def _creative_structurally_valid(recs: list[Any]) -> bool:
        for cr in recs:
            if not isinstance(cr, dict):
                return False
            for k in ("ad_variant_id", "element", "proposed_change"):
                if k not in cr:
                    return False
        return True

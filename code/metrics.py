"""Deterministic metric calculations, sensitivity checks, and rule parsing."""

from __future__ import annotations

import math
import re
from typing import Optional

from models import (
    AdLimit,
    AdRecord,
    CaseScope,
    DeliveryEvaluation,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    OutcomeReport,
    SecondaryReport,
    SensitivityAnalysis,
)


def parse_min_confirmed_outcomes(question: str) -> Optional[int]:
    """Extract minimum confirmed outcomes threshold if stated in the request text."""
    m = re.search(
        r"require\s+at\s+least\s+(\d+)\s+confirmed\s+outcomes?",
        question,
        re.IGNORECASE,
    )
    if m:
        return int(m.group(1))
    return None


def parse_ad_unit_values_from_question(question: str, as_of: str) -> dict[str, float]:
    """Extract per-ad signed contribution values from request text when effective by as_of."""
    result: dict[str, float] = {}
    # Example: "The signed contribution terms published and effective on 2026-12-15 are $22 per qualifying unit for ad_09 and $25 for ad_11."
    eff_match = re.search(
        r"effective\s+on\s+(\d{4}-\d{2}-\d{2})",
        question,
        re.IGNORECASE,
    )
    if eff_match and eff_match.group(1) > as_of:
        return result

    for m in re.finditer(
        r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)",
        question,
        re.IGNORECASE,
    ):
        result[m.group(2)] = float(m.group(1))
    return result


def parse_unit_value_from_limit_reason(reason: str) -> Optional[float]:
    """Extract signed per-order/unit contribution from ad_limits.reason if present."""
    m = re.search(
        r"contribution\s+(?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)\s+per\s+qualifying",
        reason,
        re.IGNORECASE,
    )
    if m:
        return float(m.group(1))
    return None


def is_indivisible_block_limit(limit: Optional[AdLimit], question: str) -> bool:
    """Detect whether an ad limit represents an indivisible full-block reservation."""
    if limit is not None:
        rl = limit.reason.lower()
        if any(
            kw in rl
            for kw in (
                "indivisible booking",
                "full block price",
                "no partial placement",
                "full $",
            )
        ):
            return True
    ql = question.lower()
    if "no partial blocks" in ql or "full-budget alternatives" in ql:
        return True
    return False


def resolve_unit_value_usd(
    request: MarketingRequest,
    ad_id: str,
    active_limit: Optional[AdLimit],
) -> Optional[float]:
    """Determine applicable unit contribution value for net_value calculations."""
    if active_limit is not None:
        lim_val = parse_unit_value_from_limit_reason(active_limit.reason)
        if lim_val is not None:
            return lim_val

    q_vals = parse_ad_unit_values_from_question(request.question, request.as_of)
    if ad_id in q_vals:
        return q_vals[ad_id]

    return request.outcome_value_usd


def evaluate_secondary_operator(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
) -> bool:
    """Evaluate numerator/denominator * 100 against limit_pct without float drift."""
    lhs = numerator * 100.0
    rhs = limit_pct * denominator
    if operator == "<=":
        return lhs <= rhs + 1e-9
    if operator == ">=":
        return lhs >= rhs - 1e-9
    if operator == "<":
        return lhs < rhs - 1e-9
    if operator == ">":
        return lhs > rhs + 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_secondary_status(
    rep: Optional[SecondaryReport],
    operator: str,
    limit_pct: float,
) -> tuple[Optional[float], MetricStatus, Optional[bool]]:
    """Compute secondary metric percentage, status, and meets_limit boolean."""
    if rep is None:
        return None, "unavailable", None
    if rep.numerator is None:
        return None, "pending", None
    if rep.denominator is None or rep.denominator <= 0:
        return None, "unavailable", None

    val = round(100.0 * rep.numerator / rep.denominator, 2)
    meets = evaluate_secondary_operator(rep.numerator, rep.denominator, operator, limit_pct)
    return val, "confirmed", meets


def compute_primary_metric(
    objective: str,
    spend_usd: float,
    qualifying_outcomes: Optional[int],
    outcome_status: MetricStatus,
    unit_value_usd: Optional[float],
    incentive_cost_usd: float,
) -> tuple[str, Optional[float], str, MetricStatus]:
    """Compute objective-specific primary metric (name, value, unit, status)."""
    if objective == "cost_per_outcome":
        if outcome_status != "confirmed" or qualifying_outcomes is None:
            return "cost_per_outcome", None, "USD", outcome_status
        if qualifying_outcomes <= 0:
            return "cost_per_outcome", None, "USD", "unavailable"
        return "cost_per_outcome", round(spend_usd / qualifying_outcomes, 2), "USD", "confirmed"

    if objective == "max_confirmed_outcomes":
        if outcome_status != "confirmed" or qualifying_outcomes is None:
            return "max_confirmed_outcomes", None, "count", outcome_status
        return "max_confirmed_outcomes", int(qualifying_outcomes), "count", "confirmed"

    if objective == "net_value":
        if outcome_status != "confirmed" or qualifying_outcomes is None:
            return "net_value", None, "USD", outcome_status
        if unit_value_usd is None:
            return "net_value", None, "USD", "unavailable"
        net_val = round(qualifying_outcomes * (unit_value_usd - incentive_cost_usd) - spend_usd, 2)
        return "net_value", net_val, "USD", "confirmed"

    raise ValueError(f"Unsupported objective: {objective}")


def evaluate_delivery(
    delivery: DeliveryRecord,
    outcome_by_event: dict[str, OutcomeReport],
    secondary_report: Optional[SecondaryReport],
    request: MarketingRequest,
    unit_value_usd: Optional[float],
) -> DeliveryEvaluation:
    """Compute time-filtered primary & secondary metrics for one delivery_id."""
    funnel = tuple(
        sorted(
            (r for r in outcome_by_event.values() if r.stage == "funnel"),
            key=lambda r: r.report_id,
        )
    )
    outcome_rep = outcome_by_event.get(request.success_event)
    if outcome_rep is None:
        outcome_status: MetricStatus = "unavailable"
        qualifying_outcomes: Optional[int] = None
    elif outcome_rep.count is None:
        outcome_status = "pending"
        qualifying_outcomes = None
    else:
        outcome_status = "confirmed"
        qualifying_outcomes = outcome_rep.count

    incentive = request.incentive_cost_usd or 0.0
    p_name, p_val, p_unit, p_status = compute_primary_metric(
        objective=request.objective,
        spend_usd=delivery.spend_usd,
        qualifying_outcomes=qualifying_outcomes,
        outcome_status=outcome_status,
        unit_value_usd=unit_value_usd,
        incentive_cost_usd=incentive,
    )
    sec_val, sec_status, meets = compute_secondary_status(
        secondary_report,
        request.secondary_operator,
        request.secondary_limit_pct,
    )

    net_val: Optional[float] = None
    if qualifying_outcomes is not None and unit_value_usd is not None:
        net_val = round(qualifying_outcomes * (unit_value_usd - incentive) - delivery.spend_usd, 2)

    return DeliveryEvaluation(
        delivery=delivery,
        funnel_reports=funnel,
        outcome_report=outcome_rep,
        secondary_report=secondary_report,
        qualifying_outcomes=qualifying_outcomes,
        primary_name=p_name,
        primary_value=p_val,
        primary_unit=p_unit,
        primary_status=p_status,
        secondary_value=sec_val,
        secondary_status=sec_status,
        meets_limit=meets,
        unit_value_usd=unit_value_usd,
        incentive_cost_usd=incentive,
        net_value_usd=net_val,
    )


def compute_sensitivity(
    spend_usd: float,
    qualifying_outcomes: Optional[int],
    sec_num: Optional[int],
    sec_den: Optional[int],
    operator: str,
    limit_pct: float,
    unit_value_usd: Optional[float],
    incentive_cost_usd: float,
) -> SensitivityAnalysis:
    """Compute cohort sensitivity checks (+1/+2 failures, max tolerable, -1 reversal, per-$100)."""
    outcomes_per_100 = (
        round(100.0 * qualifying_outcomes / spend_usd, 2)
        if qualifying_outcomes is not None and spend_usd > 0
        else None
    )
    nv_delta = (
        round(-(unit_value_usd - incentive_cost_usd), 2)
        if unit_value_usd is not None
        else None
    )

    if sec_num is None or sec_den is None or sec_den <= 0:
        return SensitivityAnalysis(
            max_failures_under_limit=None,
            rate_if_plus_one_failure_pct=None,
            meets_limit_if_plus_one_failure=None,
            rate_if_plus_two_failures_pct=None,
            meets_limit_if_plus_two_failures=None,
            rate_if_one_verified_fails_pct=None,
            net_value_delta_if_minus_one_outcome=nv_delta,
            outcomes_per_100_usd=outcomes_per_100,
        )

    if operator == "<=":
        max_fail = math.floor(limit_pct * sec_den / 100.0 + 1e-12)
        p1_num = min(sec_num + 1, sec_den)
        p2_num = min(sec_num + 2, sec_den)
        p1_rate = round(100.0 * p1_num / sec_den, 2)
        p2_rate = round(100.0 * p2_num / sec_den, 2)
        p1_meets = evaluate_secondary_operator(p1_num, sec_den, operator, limit_pct)
        p2_meets = evaluate_secondary_operator(p2_num, sec_den, operator, limit_pct)
        m1_rate = None
    elif operator == ">=":
        min_pass = math.ceil(limit_pct * sec_den / 100.0 - 1e-12)
        max_fail = max(0, sec_den - min_pass)
        p1_rate = None
        p2_rate = None
        p1_meets = None
        p2_meets = None
        m1_num = max(0, sec_num - 1)
        m1_rate = round(100.0 * m1_num / sec_den, 2)
    else:
        max_fail = None
        p1_rate = p2_rate = m1_rate = None
        p1_meets = p2_meets = None

    return SensitivityAnalysis(
        max_failures_under_limit=max_fail,
        rate_if_plus_one_failure_pct=p1_rate,
        meets_limit_if_plus_one_failure=p1_meets,
        rate_if_plus_two_failures_pct=p2_rate,
        meets_limit_if_plus_two_failures=p2_meets,
        rate_if_one_verified_fails_pct=m1_rate,
        net_value_delta_if_minus_one_outcome=nv_delta,
        outcomes_per_100_usd=outcomes_per_100,
    )


def pool_candidate_deliveries(
    ad: AdRecord,
    scope: CaseScope,
    delivery_evals: list[DeliveryEvaluation],
    request: MarketingRequest,
    active_limit: Optional[AdLimit],
    future_limits: tuple[AdLimit, ...],
) -> tuple[
    float,
    Optional[int],
    str,
    Optional[float],
    str,
    MetricStatus,
    Optional[int],
    Optional[int],
    Optional[float],
    MetricStatus,
    Optional[bool],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
]:
    """Pool metrics across one or more deliveries for (ad_id, scope_id)."""
    total_spend = round(sum(de.delivery.spend_usd for de in delivery_evals), 2)
    unit_val = resolve_unit_value_usd(request, ad.ad_id, active_limit)
    incentive = request.incentive_cost_usd or 0.0

    # Outcome pooling
    if all(de.outcome_report is not None and de.outcome_report.count is not None for de in delivery_evals):
        total_outcomes: Optional[int] = sum(de.qualifying_outcomes or 0 for de in delivery_evals)
        out_status: MetricStatus = "confirmed"
    elif any(de.outcome_report is not None and de.outcome_report.count is None for de in delivery_evals):
        total_outcomes = None
        out_status = "pending"
    else:
        total_outcomes = None
        out_status = "unavailable"

    p_name, p_val, p_unit, p_status = compute_primary_metric(
        objective=request.objective,
        spend_usd=total_spend,
        qualifying_outcomes=total_outcomes,
        outcome_status=out_status,
        unit_value_usd=unit_val,
        incentive_cost_usd=incentive,
    )

    # Secondary pooling
    sec_reports = [de.secondary_report for de in delivery_evals]
    if all(sr is not None and sr.numerator is not None and sr.denominator is not None for sr in sec_reports):
        sec_num: Optional[int] = sum(sr.numerator for sr in sec_reports if sr is not None and sr.numerator is not None)
        sec_den: Optional[int] = sum(sr.denominator for sr in sec_reports if sr is not None and sr.denominator is not None)
        if sec_den and sec_den > 0 and sec_num is not None:
            sec_val: Optional[float] = round(100.0 * sec_num / sec_den, 2)
            sec_status: MetricStatus = "confirmed"
            meets: Optional[bool] = evaluate_secondary_operator(
                sec_num, sec_den, request.secondary_operator, request.secondary_limit_pct
            )
        else:
            sec_val = None
            sec_status = "unavailable"
            meets = None
    elif any(sr is not None and sr.numerator is None for sr in sec_reports):
        sec_num = None
        sec_den = sum(sr.denominator for sr in sec_reports if sr is not None and sr.denominator is not None) or None
        sec_val = None
        sec_status = "pending"
        meets = None
    else:
        sec_num = None
        sec_den = None
        sec_val = None
        sec_status = "unavailable"
        meets = None

    net_val: Optional[float] = None
    nv_per_dollar: Optional[float] = None
    if total_outcomes is not None and unit_val is not None:
        net_val = round(total_outcomes * (unit_val - incentive) - total_spend, 2)
        if total_spend > 0:
            nv_per_dollar = round(net_val / total_spend, 4)

    out_per_dollar = (
        round(total_outcomes / total_spend, 6)
        if total_outcomes is not None and total_spend > 0
        else None
    )

    return (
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
    )

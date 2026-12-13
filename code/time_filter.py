"""Strict as_of cutoff filtering and snapshot resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from models import (
    ABTestRow,
    AdLimit,
    DeliveryRecord,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


@dataclass(frozen=True)
class LimitResolution:
    """Resolved ad limits for an (scope_id, ad_id) pair at as_of."""

    active_limit: Optional[AdLimit]
    superseded_limits: tuple[AdLimit, ...]
    future_effective_limits: tuple[AdLimit, ...]
    excluded_post_cutoff_ids: tuple[str, ...]


def filter_deliveries_as_of(
    deliveries: list[DeliveryRecord],
    as_of: str,
) -> tuple[list[DeliveryRecord], list[str]]:
    """Return deliveries with delivery_date <= as_of and excluded IDs."""
    valid: list[DeliveryRecord] = []
    excluded: list[str] = []
    for d in deliveries:
        if d.delivery_date <= as_of:
            valid.append(d)
        else:
            excluded.append(d.delivery_id)
    valid.sort(key=lambda x: (x.delivery_date, x.delivery_id))
    return valid, excluded


def resolve_outcome_reports_as_of(
    reports: list[OutcomeReport],
    as_of: str,
) -> tuple[dict[str, OutcomeReport], list[str]]:
    """Return latest snapshot per event with reported_on <= as_of and excluded IDs."""
    latest_by_event: dict[str, OutcomeReport] = {}
    excluded: list[str] = []
    for rep in reports:
        if rep.reported_on > as_of:
            excluded.append(rep.report_id)
            continue
        prev = latest_by_event.get(rep.event)
        if prev is None or (rep.reported_on, rep.report_id) > (prev.reported_on, prev.report_id):
            latest_by_event[rep.event] = rep
    return latest_by_event, excluded


def resolve_secondary_report_as_of(
    reports: list[SecondaryReport],
    metric_name: str,
    as_of: str,
) -> tuple[Optional[SecondaryReport], list[str]]:
    """Return latest secondary report snapshot for metric_name with reported_on <= as_of."""
    best: Optional[SecondaryReport] = None
    excluded: list[str] = []
    for rep in reports:
        if rep.metric != metric_name:
            continue
        if rep.reported_on > as_of:
            excluded.append(rep.report_id)
            continue
        if best is None or (rep.reported_on, rep.report_id) > (best.reported_on, best.report_id):
            best = rep
    return best, excluded


def _limit_rank_key(lim: AdLimit) -> tuple[str, str, int, str]:
    """Precedence key: newer effective_on, newer reported_on, signed/revised > provisional, limit_id."""
    reason_l = lim.reason.lower()
    is_provisional = "provisional" in reason_l
    is_signed_or_updated = ("signed" in reason_l or "updated" in reason_l or "supersedes" in reason_l)
    tier = 2 if (is_signed_or_updated and not is_provisional) else (0 if is_provisional else 1)
    return (lim.effective_on, lim.reported_on, tier, lim.limit_id)


def resolve_ad_limits_as_of(limits: list[AdLimit], as_of: str) -> LimitResolution:
    """Resolve active vs. future-effective vs. post-cutoff ad limits.

    Active limits require BOTH reported_on <= as_of AND effective_on <= as_of.
    Records with reported_on <= as_of but effective_on > as_of are separated into
    future_effective_limits so they never alter current spend caps.
    Records with reported_on > as_of are excluded completely as post-cutoff leakage.
    """
    active_candidates: list[AdLimit] = []
    future_effective: list[AdLimit] = []
    excluded_post_cutoff: list[str] = []

    for lim in limits:
        if lim.reported_on > as_of:
            excluded_post_cutoff.append(lim.limit_id)
        elif lim.effective_on > as_of:
            future_effective.append(lim)
        else:
            active_candidates.append(lim)

    active_candidates.sort(key=_limit_rank_key)
    future_effective.sort(key=_limit_rank_key)

    active = active_candidates[-1] if active_candidates else None
    superseded = tuple(active_candidates[:-1]) if len(active_candidates) > 1 else ()

    return LimitResolution(
        active_limit=active,
        superseded_limits=superseded,
        future_effective_limits=tuple(future_effective),
        excluded_post_cutoff_ids=tuple(sorted(excluded_post_cutoff)),
    )


def filter_ab_rows_as_of(
    rows: list[ABTestRow],
    as_of: str,
) -> tuple[list[ABTestRow], list[str]]:
    """Filter A/B test rows to reported_on <= as_of."""
    valid: list[ABTestRow] = []
    excluded: list[str] = []
    for r in rows:
        if r.reported_on <= as_of:
            valid.append(r)
        else:
            excluded.append(f"{r.comparison_id}:{r.arm_id}:{r.delivery_id}")
    return valid, excluded


def filter_video_segments_as_of(
    segments: list[VideoSegmentMetric],
    as_of: str,
) -> tuple[list[VideoSegmentMetric], list[str]]:
    """Filter video segment metrics to reported_on <= as_of, sorted by start time."""
    valid: list[VideoSegmentMetric] = []
    excluded: list[str] = []
    for s in segments:
        if s.reported_on <= as_of:
            valid.append(s)
        else:
            excluded.append(s.segment_report_id)
    valid.sort(key=lambda s: (s.segment_start_ms, s.segment_end_ms, s.segment_report_id))
    return valid, excluded

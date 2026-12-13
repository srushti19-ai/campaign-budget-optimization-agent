"""Typed data models for the deterministic marketing evidence and allocation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
ObjectiveType = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
SecondaryOperator = Literal["<=", ">="]


@dataclass(frozen=True)
class MarketingRequest:
    """One client budget decision row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True)
class CampaignBrief:
    """Parsed campaign brief markdown metadata."""

    campaign_id: str
    title: str
    brand: str
    source_file: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_usd: Optional[float]
    testing_allowance_usd: Optional[float]
    decision_deadline_text: str
    raw_text: str


@dataclass(frozen=True)
class AdRecord:
    """Row from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: str
    cta: str
    media_paths: tuple[str, ...]
    ad_source: str  # 'campaign' or 'peer'
    brand: str


@dataclass(frozen=True)
class CaseScope:
    """Row from case_scopes.sqlite."""

    scope_id: str
    case_id: Optional[str]
    country: str
    region: Optional[str]
    audience: str
    platform: str
    channel: str
    device: Optional[str]
    os: Optional[str]
    language: Optional[str]
    age_band: Optional[str]
    eligible: Optional[int]
    max_spend_usd: Optional[float]


@dataclass(frozen=True)
class AdLimit:
    """Row from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float]
    remaining_capacity: Optional[int]
    effective_on: str
    reported_on: str
    reason: str


@dataclass(frozen=True)
class DeliveryRecord:
    """Row from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int]
    video_starts: Optional[int]
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class OutcomeReport:
    """Row from outcome_reports.sqlite."""

    report_id: str
    delivery_id: str
    event: str
    stage: str  # 'funnel' or 'outcome'
    count: Optional[int]
    reported_on: str
    settles_on: Optional[str]
    measurement_definition: Optional[str]


@dataclass(frozen=True)
class SecondaryReport:
    """Row from secondary_reports.sqlite."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int]
    denominator: Optional[int]
    window_days: int
    reported_on: str
    settles_on: Optional[str]


@dataclass(frozen=True)
class ABTestRow:
    """Row from ab_tests.sqlite."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True)
class VideoSegmentMetric:
    """Row from video_segment_metrics.sqlite."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int]
    reported_on: str

    @property
    def timestamp_range(self) -> str:
        """Format millisecond bounds as MM:SS–MM:SS (with fractional seconds if non-integer)."""
        return f"{_fmt_ms(self.segment_start_ms)}–{_fmt_ms(self.segment_end_ms)}"

    @property
    def cta_clicks_per_100_starts(self) -> Optional[float]:
        """CTA clicks per 100 playbacks at segment start."""
        if self.cta_clicks is None or self.playbacks_at_start <= 0:
            return None
        return round(100.0 * self.cta_clicks / self.playbacks_at_start, 2)


def _fmt_ms(ms: int) -> str:
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    rem = total_sec - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


@dataclass(frozen=True)
class DeliveryEvaluation:
    """Time-filtered metrics for a single delivery_id."""

    delivery: DeliveryRecord
    funnel_reports: tuple[OutcomeReport, ...]
    outcome_report: Optional[OutcomeReport]
    secondary_report: Optional[SecondaryReport]
    qualifying_outcomes: Optional[int]
    primary_name: str
    primary_value: Optional[float]
    primary_unit: str
    primary_status: MetricStatus
    secondary_value: Optional[float]
    secondary_status: MetricStatus
    meets_limit: Optional[bool]
    unit_value_usd: Optional[float]
    incentive_cost_usd: float
    net_value_usd: Optional[float]


@dataclass(frozen=True)
class SensitivityAnalysis:
    """Deterministic sensitivity and stress-test calculations for a cohort."""

    max_failures_under_limit: Optional[int]
    rate_if_plus_one_failure_pct: Optional[float]
    meets_limit_if_plus_one_failure: Optional[bool]
    rate_if_plus_two_failures_pct: Optional[float]
    meets_limit_if_plus_two_failures: Optional[bool]
    rate_if_one_verified_fails_pct: Optional[float]
    net_value_delta_if_minus_one_outcome: Optional[float]
    outcomes_per_100_usd: Optional[float]


@dataclass(frozen=True)
class CandidateEvaluation:
    """Aggregated evaluation of an (ad_id, scope_id) candidate as of request.as_of."""

    ad: AdRecord
    scope: CaseScope
    deliveries: tuple[DeliveryEvaluation, ...]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary_name: str
    primary_value: Optional[float]
    primary_unit: str
    primary_status: MetricStatus
    secondary_metric: str
    secondary_value: Optional[float]
    secondary_numerator: Optional[int]
    secondary_denominator: Optional[int]
    secondary_status: MetricStatus
    secondary_operator: str
    secondary_limit_pct: float
    meets_limit: Optional[bool]
    unit_value_usd: Optional[float]
    incentive_cost_usd: float
    net_value_usd: Optional[float]
    net_value_per_dollar: Optional[float]
    outcomes_per_dollar: Optional[float]
    active_ad_limit: Optional[AdLimit]
    future_reported_limits: tuple[AdLimit, ...]
    effective_max_spend_usd: Optional[float]
    remaining_capacity: Optional[int]
    is_indivisible_block: bool
    block_price_usd: Optional[float]
    projected_outcomes: Optional[int]
    projected_net_value_usd: Optional[float]
    block_fits_budget: Optional[bool]
    sensitivity: SensitivityAnalysis
    min_confirmed_outcomes_required: Optional[int]
    is_fundable: bool
    exclusion_reasons: tuple[str, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class AllocationItem:
    """Single allocation entry matching output.csv allocations_json schema."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: float

    def to_output_dict(self) -> dict[str, Any]:
        val: int | float = int(self.allocation_usd) if self.allocation_usd == int(self.allocation_usd) else round(self.allocation_usd, 2)
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": val,
        }


@dataclass(frozen=True)
class AllocationPlan:
    """Complete deterministic allocation plan and budget reconciliation."""

    allocations: tuple[AllocationItem, ...]
    total_allocated_usd: float
    unallocated_budget_usd: float
    budget_usd: float
    allocation_notes: tuple[str, ...]


@dataclass(frozen=True)
class ABArmSummary:
    """Pooled metrics for one arm of an A/B comparison as of as_of."""

    arm_id: str
    ad_ids: tuple[str, ...]
    delivery_ids: tuple[str, ...]
    scope_ids: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary_value: Optional[float]
    primary_status: MetricStatus
    secondary_numerator: Optional[int]
    secondary_denominator: Optional[int]
    secondary_value: Optional[float]
    secondary_status: MetricStatus
    meets_limit: Optional[bool]
    assignment_methods: tuple[str, ...]
    changed_elements: tuple[str, ...]
    held_fixed_notes: tuple[str, ...]
    report_ids: tuple[str, ...]


@dataclass(frozen=True)
class ABComparisonEvidence:
    """Completed A/B comparison visible as of as_of."""

    comparison_id: str
    reported_on: str
    arms: tuple[ABArmSummary, ...]
    all_arms_settled: bool
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class PeerBenchmarkEvidence:
    """Peer ad and any observed peer deliveries visible by as_of."""

    ad: AdRecord
    deliveries: tuple[DeliveryEvaluation, ...]
    scopes: tuple[CaseScope, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class CaseEvidencePack:
    """Complete deterministic, time-filtered evidence pack for a marketing request."""

    request: MarketingRequest
    brief: CampaignBrief
    eligible_scopes: tuple[CaseScope, ...]
    ineligible_scopes: tuple[CaseScope, ...]
    campaign_ads: tuple[AdRecord, ...]
    peer_benchmarks: tuple[PeerBenchmarkEvidence, ...]
    candidates: tuple[CandidateEvaluation, ...]
    ab_comparisons: tuple[ABComparisonEvidence, ...]
    video_segments: dict[str, tuple[VideoSegmentMetric, ...]]
    allocation_plan: AllocationPlan
    excluded_future_records: dict[str, tuple[str, ...]] = field(default_factory=dict)
    source_ids: tuple[str, ...] = ()

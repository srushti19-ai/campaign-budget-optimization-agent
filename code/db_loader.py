"""Read-only SQLite, CSV, and campaign brief loader."""

from __future__ import annotations

from contextlib import closing
import csv
import re
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

from models import (
    ABTestRow,
    AdLimit,
    AdRecord,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


def _open_ro(db_path: Path):
    if not db_path.exists():
        raise FileNotFoundError(f"Missing SQLite database: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return closing(conn)


def _opt_float(val: str | None) -> Optional[float]:
    if val is None or val.strip() == "":
        return None
    return float(val)


def _parse_usd_number(text: str) -> Optional[float]:
    m = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", text)
    if m2:
        return float(m2.group(1))
    return None


def parse_campaign_brief(path: Path) -> CampaignBrief:
    """Parse one markdown file from dataset/campaign_briefs/."""
    raw = path.read_text(encoding="utf-8")
    lines = [ln.rstrip() for ln in raw.splitlines()]

    title = ""
    brand = ""
    campaign_id = ""
    current_section = ""
    about_lines: list[str] = []
    primary_metric = ""
    qualifying_outcome = ""
    total_budget: Optional[float] = None
    testing_allowance: Optional[float] = None
    deadline = ""

    for line in lines:
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            brand = title.split("·")[0].strip() if "·" in title else title
            continue
        cid_match = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", line)
        if cid_match:
            campaign_id = cid_match.group(1).strip()
            continue
        if line.startswith("## "):
            current_section = line[3:].strip().lower()
            continue

        stripped = line.strip()
        if not stripped:
            continue

        if current_section == "what the campaign is about":
            about_lines.append(stripped)
        elif current_section == "success criteria":
            if "**Primary metric**" in stripped:
                primary_metric = stripped.split("**Primary metric**", 1)[1].strip(" :-")
            elif "**Qualifying outcome**" in stripped:
                qualifying_outcome = stripped.split("**Qualifying outcome**", 1)[1].strip(" :-")
        elif current_section == "budget":
            if "**Total budget**" in stripped:
                total_budget = _parse_usd_number(stripped)
            elif "**Testing allowance**" in stripped:
                testing_allowance = _parse_usd_number(stripped)
            elif "**Decision deadline**" in stripped:
                deadline = stripped.split("**Decision deadline**", 1)[1].strip(" :-")

    if not campaign_id:
        raise ValueError(f"Campaign ID missing in brief: {path}")

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        brand=brand,
        source_file=path.name,
        about=" ".join(about_lines),
        primary_metric_text=primary_metric,
        qualifying_outcome_text=qualifying_outcome,
        total_budget_usd=total_budget,
        testing_allowance_usd=testing_allowance,
        decision_deadline_text=deadline,
        raw_text=raw,
    )


def load_requests_csv(csv_path: Path) -> list[MarketingRequest]:
    """Load marketing_requests.csv or sample_marketing_requests.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing requests CSV: {csv_path}")
    requests: list[MarketingRequest] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"].strip(),
                    campaign_id=row["campaign_id"].strip(),
                    question=row["question"].strip(),
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip(),
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"].strip(),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
                    incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=row["secondary_operator"].strip(),
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests


class DatasetStore:
    """In-memory indexed read-only store over all 8 SQLite DBs and 30 campaign briefs."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs: dict[str, CampaignBrief] = {}
        self.ads_by_id: dict[str, AdRecord] = {}
        self.ads_by_campaign: dict[str, list[AdRecord]] = {}
        self.scopes_by_id: dict[str, CaseScope] = {}
        self.scopes_by_case: dict[str, list[CaseScope]] = {}
        self.peer_scopes: list[CaseScope] = []
        self.ad_limits_by_scope_ad: dict[tuple[str, str], list[AdLimit]] = {}
        self.deliveries_by_id: dict[str, DeliveryRecord] = {}
        self.deliveries_by_scope: dict[str, list[DeliveryRecord]] = {}
        self.deliveries_by_ad: dict[str, list[DeliveryRecord]] = {}
        self.outcomes_by_delivery: dict[str, list[OutcomeReport]] = {}
        self.secondary_by_delivery: dict[str, list[SecondaryReport]] = {}
        self.ab_rows_by_comparison: dict[str, list[ABTestRow]] = {}
        self.comparisons_by_delivery: dict[str, set[str]] = {}
        self.video_segments_by_delivery: dict[str, list[VideoSegmentMetric]] = {}

        self._load_all()

    def _load_all(self) -> None:
        brief_dir = self.dataset_dir / "campaign_briefs"
        if not brief_dir.is_dir():
            raise FileNotFoundError(f"Missing campaign_briefs directory: {brief_dir}")
        for md_path in sorted(brief_dir.glob("*.md")):
            brief = parse_campaign_brief(md_path)
            self.briefs[brief.campaign_id] = brief

        self._load_ads()
        self._load_case_scopes()
        self._load_ad_limits()
        self._load_deliveries()
        self._load_outcomes()
        self._load_secondary()
        self._load_ab_tests()
        self._load_video_segments()

    def _load_ads(self) -> None:
        with _open_ro(self.dataset_dir / "ads.sqlite") as conn:
            for r in conn.execute(
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads"
            ):
                raw_media = (r["media_path"] or "").strip()
                media_paths = tuple(p.strip() for p in raw_media.splitlines() if p.strip())
                ad = AdRecord(
                    ad_id=r["ad_id"],
                    campaign_id=r["campaign_id"],
                    ad_copy=r["ad_copy"] or "",
                    cta=r["cta"] or "",
                    media_paths=media_paths,
                    ad_source=r["ad_source"],
                    brand=r["brand"],
                )
                self.ads_by_id[ad.ad_id] = ad
                self.ads_by_campaign.setdefault(ad.campaign_id, []).append(ad)

    def _load_case_scopes(self) -> None:
        with _open_ro(self.dataset_dir / "case_scopes.sqlite") as conn:
            for r in conn.execute(
                "SELECT scope_id, case_id, country, region, audience, platform, channel, "
                "device, os, language, age_band, eligible, max_spend_usd FROM case_scopes"
            ):
                sc = CaseScope(
                    scope_id=r["scope_id"],
                    case_id=r["case_id"],
                    country=r["country"],
                    region=r["region"],
                    audience=r["audience"],
                    platform=r["platform"],
                    channel=r["channel"],
                    device=r["device"],
                    os=r["os"],
                    language=r["language"],
                    age_band=r["age_band"],
                    eligible=r["eligible"],
                    max_spend_usd=r["max_spend_usd"],
                )
                self.scopes_by_id[sc.scope_id] = sc
                if sc.case_id is None:
                    self.peer_scopes.append(sc)
                else:
                    self.scopes_by_case.setdefault(sc.case_id, []).append(sc)

    def _load_ad_limits(self) -> None:
        with _open_ro(self.dataset_dir / "ad_limits.sqlite") as conn:
            for r in conn.execute(
                "SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, "
                "effective_on, reported_on, reason FROM ad_limits"
            ):
                lim = AdLimit(
                    limit_id=r["limit_id"],
                    scope_id=r["scope_id"],
                    ad_id=r["ad_id"],
                    max_spend_usd=r["max_spend_usd"],
                    remaining_capacity=r["remaining_capacity"],
                    effective_on=r["effective_on"],
                    reported_on=r["reported_on"],
                    reason=r["reason"],
                )
                self.ad_limits_by_scope_ad.setdefault((lim.scope_id, lim.ad_id), []).append(lim)

    def _load_deliveries(self) -> None:
        with _open_ro(self.dataset_dir / "delivery_report.sqlite") as conn:
            for r in conn.execute(
                "SELECT delivery_id, scope_id, delivery_date, impressions, clicks, "
                "interactions, video_starts, spend_usd, ad_id FROM delivery_report"
            ):
                d = DeliveryRecord(
                    delivery_id=r["delivery_id"],
                    scope_id=r["scope_id"],
                    delivery_date=r["delivery_date"],
                    impressions=r["impressions"],
                    clicks=r["clicks"],
                    interactions=r["interactions"],
                    video_starts=r["video_starts"],
                    spend_usd=float(r["spend_usd"]),
                    ad_id=r["ad_id"],
                )
                self.deliveries_by_id[d.delivery_id] = d
                self.deliveries_by_scope.setdefault(d.scope_id, []).append(d)
                self.deliveries_by_ad.setdefault(d.ad_id, []).append(d)

    def _load_outcomes(self) -> None:
        with _open_ro(self.dataset_dir / "outcome_reports.sqlite") as conn:
            for r in conn.execute(
                "SELECT report_id, delivery_id, event, stage, count, reported_on, "
                "settles_on, measurement_definition FROM outcome_reports"
            ):
                rep = OutcomeReport(
                    report_id=r["report_id"],
                    delivery_id=r["delivery_id"],
                    event=r["event"],
                    stage=r["stage"],
                    count=r["count"],
                    reported_on=r["reported_on"],
                    settles_on=r["settles_on"],
                    measurement_definition=r["measurement_definition"],
                )
                self.outcomes_by_delivery.setdefault(rep.delivery_id, []).append(rep)

    def _load_secondary(self) -> None:
        with _open_ro(self.dataset_dir / "secondary_reports.sqlite") as conn:
            for r in conn.execute(
                "SELECT report_id, delivery_id, metric, numerator, denominator, "
                "window_days, reported_on, settles_on FROM secondary_reports"
            ):
                rep = SecondaryReport(
                    report_id=r["report_id"],
                    delivery_id=r["delivery_id"],
                    metric=r["metric"],
                    numerator=r["numerator"],
                    denominator=r["denominator"],
                    window_days=r["window_days"],
                    reported_on=r["reported_on"],
                    settles_on=r["settles_on"],
                )
                self.secondary_by_delivery.setdefault(rep.delivery_id, []).append(rep)

    def _load_ab_tests(self) -> None:
        with _open_ro(self.dataset_dir / "ab_tests.sqlite") as conn:
            for r in conn.execute(
                "SELECT comparison_id, arm_id, delivery_id, assignment_method, "
                "changed_element, held_fixed, reported_on FROM ab_tests"
            ):
                row = ABTestRow(
                    comparison_id=r["comparison_id"],
                    arm_id=r["arm_id"],
                    delivery_id=r["delivery_id"],
                    assignment_method=r["assignment_method"],
                    changed_element=r["changed_element"],
                    held_fixed=r["held_fixed"],
                    reported_on=r["reported_on"],
                )
                self.ab_rows_by_comparison.setdefault(row.comparison_id, []).append(row)
                self.comparisons_by_delivery.setdefault(row.delivery_id, set()).add(row.comparison_id)

    def _load_video_segments(self) -> None:
        with _open_ro(self.dataset_dir / "video_segment_metrics.sqlite") as conn:
            for r in conn.execute(
                "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, "
                "playbacks_at_start, playbacks_at_end, cta_clicks, reported_on "
                "FROM video_segment_metrics"
            ):
                seg = VideoSegmentMetric(
                    segment_report_id=r["segment_report_id"],
                    delivery_id=r["delivery_id"],
                    segment_start_ms=r["segment_start_ms"],
                    segment_end_ms=r["segment_end_ms"],
                    playbacks_at_start=r["playbacks_at_start"],
                    playbacks_at_end=r["playbacks_at_end"],
                    cta_clicks=r["cta_clicks"],
                    reported_on=r["reported_on"],
                )
                self.video_segments_by_delivery.setdefault(seg.delivery_id, []).append(seg)

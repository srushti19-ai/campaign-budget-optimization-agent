"""Request intent parsing and deterministic A/B test cost & timeline feasibility analysis."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

from models import CaseEvidencePack


MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


@dataclass(frozen=True)
class TestFeasibilityOption:
    """Deterministic cost & schedule feasibility for one proposed test slot/option."""

    label: str
    estimated_cost_usd: Optional[float]
    available_for_test_usd: float
    fits_budget: Optional[bool]
    start_date: Optional[str]
    delivery_days: Optional[int]
    review_days: Optional[int]
    result_date: Optional[str]
    deadline_date: Optional[str]
    fits_deadline: Optional[bool]
    recipients_per_arm: Optional[int]
    available_per_arm: Optional[int]
    daily_per_arm: Optional[int]
    has_audit_warning: bool
    source_id: str


@dataclass(frozen=True)
class RequestAnalysis:
    """Structured interpretation of a marketing request and embedded operational rules."""

    case_id: str
    asks_for_test_proposal: bool
    asks_for_creative_rec: bool
    asks_about_ab_test: bool
    asks_about_peer_benchmark: bool
    asks_about_video_segment: bool
    asks_about_sensitivity: bool
    asks_for_new_creative_brief: bool
    mentioned_ad_ids: tuple[str, ...]
    mentioned_delivery_ids: tuple[str, ...]
    test_options: tuple[TestFeasibilityOption, ...]
    primary_test_option: Optional[TestFeasibilityOption]


def _parse_date_ref(text: str, default_year: int) -> Optional[str]:
    iso = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if iso:
        return iso.group(1)
    md = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2})\b",
        text,
        re.IGNORECASE,
    )
    if md:
        m = MONTH_MAP[md.group(1).lower()]
        d = int(md.group(2))
        return date(default_year, m, d).isoformat()
    return None


def _parse_word_or_int(token: str) -> int:
    tl = token.lower().strip()
    if tl in WORD_NUMS:
        return WORD_NUMS[tl]
    return int(tl)


def _extract_question_test_deadline(question: str, default_year: int) -> Optional[str]:
    m = re.search(
        r"(?:report|results?|settle|by|before)\s+(?:by\s+|on\s+)?"
        r"(\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+\d{1,2})",
        question,
        re.IGNORECASE,
    )
    if m:
        return _parse_date_ref(m.group(1), default_year)
    return None


def _extract_test_option_from_text(
    label: str,
    text: str,
    available_usd: float,
    default_year: int,
    deadline_date: Optional[str],
    source_id: str,
) -> Optional[TestFeasibilityOption]:
    """Parse test media cost, setup fee, capacity, and timing from request or limit text."""
    # Check total cost or per-arm cost
    per_arm_m = re.search(
        r"\$([0-9]+(?:\.[0-9]+)?)[\s-]+(?:of\s+media[\s-]+)?(?:for\s+each|per)[\s-]+arm",
        text,
        re.IGNORECASE,
    )
    total_cost_m = re.search(
        r"(?:costs?|total)\s+\$([0-9]+(?:\.[0-9]+)?)\s+total",
        text,
        re.IGNORECASE,
    )
    setup_m = re.search(
        r"setup\s+(?:is\s+|fee\s+is\s+)?\$([0-9]+(?:\.[0-9]+)?)",
        text,
        re.IGNORECASE,
    )

    est_cost: Optional[float] = None
    if total_cost_m:
        est_cost = float(total_cost_m.group(1))
    elif per_arm_m:
        setup_fee = float(setup_m.group(1)) if setup_m else 0.0
        est_cost = round(2.0 * float(per_arm_m.group(1)) + setup_fee, 2)

    if est_cost is None:
        return None

    fits_budget = available_usd + 1e-9 >= est_cost

    # Start date
    start_date: Optional[str] = None
    start_m = re.search(
        r"(?:slot\s+is|starts?\s+(?:on\s+)?|begins?\s+)([^\.,;]+)",
        text,
        re.IGNORECASE,
    )
    if start_m:
        start_date = _parse_date_ref(start_m.group(1), default_year)

    # Recipients / capacity / rate
    rec_m = re.search(
        r"(?:book|takes?|needs?)\s+(\d+)\s+(?:distinct\s+|unique\s+|assigned\s+)?(?:eligible\s+)?(?:recipients|people|users)",
        text,
        re.IGNORECASE,
    )
    avail_m = re.search(
        r"(?:with|has)\s+(\d+)\s+(?:approved\s+unique\s+)?(?:users\s+)?available\s+per\s+arm",
        text,
        re.IGNORECASE,
    )
    rate_m = re.search(
        r"(?:(\d+)\s+assigned\s+per\s+arm\s+per\s+day|assign\s+(\d+)\s+per\s+arm\s+each\s+day|delivers?\s+(\d+)\s+per\s+arm\s+per\s+day)",
        text,
        re.IGNORECASE,
    )
    rev_m = re.search(
        r"allow\s+(one|two|three|four|five|six|seven|\d+)\s+(?:more\s+)?days?\s+after\s+delivery",
        text,
        re.IGNORECASE,
    )

    recipients = int(rec_m.group(1)) if rec_m else None
    available = int(avail_m.group(1)) if avail_m else None
    daily = next((int(g) for g in rate_m.groups() if g is not None), None) if rate_m else None
    review_days = _parse_word_or_int(rev_m.group(1)) if rev_m else None

    delivery_days: Optional[int] = None
    if recipients is not None and daily is not None and daily > 0:
        delivery_days = math.ceil(recipients / daily)

    result_date: Optional[str] = None
    if start_date is not None and delivery_days is not None and review_days is not None:
        sd = datetime.strptime(start_date, "%Y-%m-%d").date()
        result_date = (sd + timedelta(days=delivery_days + review_days)).isoformat()

    fits_deadline: Optional[bool] = None
    if result_date is not None and deadline_date is not None:
        fits_deadline = result_date <= deadline_date
        if available is not None and recipients is not None and recipients > available:
            fits_deadline = False

    has_warning = any(
        kw in text.lower()
        for kw in ("not been deduplicated", "provisional", "not approved")
    )

    return TestFeasibilityOption(
        label=label,
        estimated_cost_usd=est_cost,
        available_for_test_usd=round(available_usd, 2),
        fits_budget=fits_budget,
        start_date=start_date,
        delivery_days=delivery_days,
        review_days=review_days,
        result_date=result_date,
        deadline_date=deadline_date,
        fits_deadline=fits_deadline,
        recipients_per_arm=recipients,
        available_per_arm=available,
        daily_per_arm=daily,
        has_audit_warning=has_warning,
        source_id=source_id,
    )


def analyze_request(pack: CaseEvidencePack) -> RequestAnalysis:
    """Analyze the request prompt and embedded limit texts for intents and test feasibility."""
    q = pack.request.question
    ql = q.lower()
    default_year = int(pack.request.as_of[:4])
    available_usd = pack.allocation_plan.unallocated_budget_usd
    deadline_date = _extract_question_test_deadline(q, default_year)

    asks_test = bool(
        re.search(
            r"\b(propose|design|draft|sketch|recommend|price|specify|wants?)\b[^.]*\b(test|experiment|comparison|follow-up)\b"
            r"|\b(a/b test|controlled test|opening-shot test|follow-up test|test slot|both arms|per arm|two-arm)\b"
            r"|\bisolate\b[^.]*\b(claim|framing|element|effect|change)\b",
            ql,
        )
    )
    asks_creative = bool(
        asks_test
        or re.search(
            r"\b(creative|opening|timestamp|copy|sentence|caption|image|still|video|clip|brief|edit|crop|artwork)\b",
            ql,
        )
    )
    asks_ab = bool(pack.ab_comparisons) or ("comparison" in ql or "test" in ql or "arm" in ql)
    asks_peer = bool(re.search(r"\b(peer|competitor|past campaign)\b", ql))
    asks_video = bool(pack.video_segments) or bool(re.search(r"\b(video|timestamp|opening|playback|selector)\b", ql))
    asks_sens = bool(
        re.search(
            r"\b(stress-test|tolerate|additional return|one more|second substitution|reversed|cushion|percentage-point gap|room if)\b",
            ql,
        )
    )
    asks_brief = bool(re.search(r"\b(new creative|brief|make it|new cut)\b", ql))

    mentioned_ads = tuple(dict.fromkeys(re.findall(r"\bad_\d+\b", q)))
    mentioned_delivs = tuple(dict.fromkeys(re.findall(r"\bdelivery_\d+\b", q)))

    options: list[TestFeasibilityOption] = []
    # Check question text first
    q_opt = _extract_test_option_from_text(
        label="request_test",
        text=q,
        available_usd=available_usd,
        default_year=default_year,
        deadline_date=deadline_date,
        source_id=pack.request.case_id,
    )
    if q_opt is not None:
        options.append(q_opt)

    # Check active ad_limits.reason texts for test slot terms
    seen_limit_ids: set[str] = set()
    for c in pack.candidates:
        lim = c.active_ad_limit
        if lim is None or lim.limit_id in seen_limit_ids:
            continue
        seen_limit_ids.add(lim.limit_id)
        # Handle single or dual standard/accelerated options
        if "standard costs" in lim.reason.lower() and "accelerated costs" in lim.reason.lower():
            std_part = lim.reason.split("Accelerated")[0]
            acc_part = "Accelerated" + lim.reason.split("Accelerated", 1)[1]
            # Inherit start date & review days from header sentence
            hdr = lim.reason.split("Standard")[0]
            for lbl, part in (("standard", hdr + " " + std_part), ("accelerated", hdr + " " + acc_part)):
                opt = _extract_test_option_from_text(
                    label=lbl,
                    text=part,
                    available_usd=available_usd,
                    default_year=default_year,
                    deadline_date=deadline_date,
                    source_id=lim.limit_id,
                )
                if opt is not None:
                    options.append(opt)
        else:
            opt = _extract_test_option_from_text(
                label=lim.limit_id,
                text=lim.reason,
                available_usd=available_usd,
                default_year=default_year,
                deadline_date=deadline_date,
                source_id=lim.limit_id,
            )
            if opt is not None:
                options.append(opt)

    # Choose primary non-warning test option if multiple exist
    clean_opts = [o for o in options if not o.has_audit_warning]
    primary_opt = clean_opts[0] if clean_opts else (options[0] if options else None)

    return RequestAnalysis(
        case_id=pack.request.case_id,
        asks_for_test_proposal=asks_test,
        asks_for_creative_rec=asks_creative,
        asks_about_ab_test=asks_ab,
        asks_about_peer_benchmark=asks_peer,
        asks_about_video_segment=asks_video,
        asks_about_sensitivity=asks_sens,
        asks_for_new_creative_brief=asks_brief,
        mentioned_ad_ids=mentioned_ads,
        mentioned_delivery_ids=mentioned_delivs,
        test_options=tuple(options),
        primary_test_option=primary_opt,
    )

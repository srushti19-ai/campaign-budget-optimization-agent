"""Budget validation, constraint enforcement, and deterministic allocation."""

from __future__ import annotations

import math
from typing import Optional

from models import (
    AllocationItem,
    AllocationPlan,
    CandidateEvaluation,
    CaseScope,
    MarketingRequest,
)


def compute_effective_cap(
    scope: CaseScope,
    candidate_limit_usd: Optional[float],
    remaining_capacity: Optional[int],
    budget_usd: float,
) -> Optional[float]:
    """Compute maximum allowable spend for an (ad_id, scope_id) pair."""
    if scope.eligible != 1:
        return 0.0
    if remaining_capacity is not None and remaining_capacity <= 0:
        return 0.0

    caps: list[float] = [budget_usd]
    if scope.max_spend_usd is not None:
        caps.append(scope.max_spend_usd)
    if candidate_limit_usd is not None:
        caps.append(candidate_limit_usd)
    return max(0.0, min(caps))


def project_block_outcomes(
    block_price_usd: float,
    historical_spend_usd: float,
    historical_outcomes: Optional[int],
) -> Optional[int]:
    """Project whole qualifying outcomes for a block quote (rounded down)."""
    if historical_outcomes is None or historical_spend_usd <= 0 or block_price_usd <= 0:
        return None
    return math.floor((block_price_usd / historical_spend_usd) * historical_outcomes + 1e-12)


def _rank_key_standard(c: CandidateEvaluation, objective: str) -> tuple:
    """Deterministic objective-specific ranking key (smaller sorts first)."""
    if objective == "cost_per_outcome":
        cpo = c.primary_value if c.primary_value is not None else float("inf")
        outcomes = -(c.qualifying_outcomes or 0)
        return (cpo, outcomes, c.ad.ad_id, c.scope.scope_id)
    if objective == "net_value":
        nv_per_d = -(c.net_value_per_dollar if c.net_value_per_dollar is not None else float("-inf"))
        nv = -(c.net_value_usd if c.net_value_usd is not None else float("-inf"))
        return (nv_per_d, nv, c.ad.ad_id, c.scope.scope_id)
    if objective == "max_confirmed_outcomes":
        opd = -(c.outcomes_per_dollar if c.outcomes_per_dollar is not None else float("-inf"))
        outcomes = -(c.qualifying_outcomes or 0)
        return (opd, outcomes, c.ad.ad_id, c.scope.scope_id)
    raise ValueError(f"Unsupported objective: {objective}")


def _rank_key_block(c: CandidateEvaluation, objective: str) -> tuple:
    """Ranking key for indivisible block alternatives (smaller sorts first)."""
    if objective == "max_confirmed_outcomes":
        proj_out = -(c.projected_outcomes if c.projected_outcomes is not None else -1)
        return (proj_out, c.block_price_usd or float("inf"), c.ad.ad_id)
    if objective == "net_value":
        proj_nv = -(c.projected_net_value_usd if c.projected_net_value_usd is not None else float("-inf"))
        return (proj_nv, c.block_price_usd or float("inf"), c.ad.ad_id)
    cpo = c.primary_value if c.primary_value is not None else float("inf")
    return (cpo, c.block_price_usd or float("inf"), c.ad.ad_id)


def solve_allocation(
    request: MarketingRequest,
    eligible_scopes: tuple[CaseScope, ...],
    candidates: tuple[CandidateEvaluation, ...],
) -> AllocationPlan:
    """Allocate request.budget_usd across fundable candidates respecting all caps."""
    budget = round(request.budget_usd, 2)
    notes: list[str] = []

    if budget <= 0:
        return AllocationPlan(
            allocations=(),
            total_allocated_usd=0.0,
            unallocated_budget_usd=0.0,
            budget_usd=budget,
            allocation_notes=("Request budget is zero.",),
        )

    fundable = [c for c in candidates if c.is_fundable]
    if not fundable:
        return AllocationPlan(
            allocations=(),
            total_allocated_usd=0.0,
            unallocated_budget_usd=budget,
            budget_usd=budget,
            allocation_notes=("No fundable candidates meet eligibility, confirmation, and secondary limits.",),
        )

    # Check if this decision evaluates indivisible full-block alternatives
    block_candidates = [c for c in fundable if c.is_indivisible_block]
    if block_candidates and len(block_candidates) == len(fundable):
        feasible_blocks = [
            c
            for c in block_candidates
            if c.block_fits_budget
            and c.block_price_usd is not None
            and (request.objective != "net_value" or (c.projected_net_value_usd is not None and c.projected_net_value_usd > 0))
        ]
        if not feasible_blocks:
            return AllocationPlan(
                allocations=(),
                total_allocated_usd=0.0,
                unallocated_budget_usd=budget,
                budget_usd=budget,
                allocation_notes=("No indivisible block satisfies budget and positive objective constraints.",),
            )
        feasible_blocks.sort(key=lambda c: _rank_key_block(c, request.objective))
        best = feasible_blocks[0]
        amount = round(best.block_price_usd or 0.0, 2)
        unalloc = round(budget - amount, 2)
        notes.append(f"Selected indivisible block {best.ad.ad_id} in {best.scope.scope_id} for ${amount}.")
        return AllocationPlan(
            allocations=(
                AllocationItem(
                    ad_variant_id=best.ad.ad_id,
                    scope_id=best.scope.scope_id,
                    allocation_usd=amount,
                ),
            ),
            total_allocated_usd=amount,
            unallocated_budget_usd=unalloc,
            budget_usd=budget,
            allocation_notes=tuple(notes),
        )

    # Standard divisible / capped rollout allocation
    remaining_budget = budget
    remaining_scope_cap: dict[str, float] = {
        sc.scope_id: (sc.max_spend_usd if sc.max_spend_usd is not None else budget)
        for sc in eligible_scopes
    }

    ranked = sorted(fundable, key=lambda c: _rank_key_standard(c, request.objective))
    allocations: list[AllocationItem] = []

    for c in ranked:
        if remaining_budget <= 1e-9:
            break
        if c.is_indivisible_block:
            # Mixed indivisible candidate alongside regular ones: only book exact block price if it fits
            price = c.block_price_usd or 0.0
            scope_rem = remaining_scope_cap.get(c.scope.scope_id, 0.0)
            if price > 0 and price <= remaining_budget + 1e-9 and price <= scope_rem + 1e-9:
                alloc_amt = round(price, 2)
                allocations.append(AllocationItem(c.ad.ad_id, c.scope.scope_id, alloc_amt))
                remaining_budget = round(remaining_budget - alloc_amt, 2)
                remaining_scope_cap[c.scope.scope_id] = round(scope_rem - alloc_amt, 2)
            continue

        if request.objective == "net_value" and (c.net_value_usd is None or c.net_value_usd <= 0):
            notes.append(f"Skipped {c.ad.ad_id} in {c.scope.scope_id}: non-positive net value.")
            continue

        scope_rem = remaining_scope_cap.get(c.scope.scope_id, 0.0)
        ad_cap = (
            c.active_ad_limit.max_spend_usd
            if c.active_ad_limit is not None and c.active_ad_limit.max_spend_usd is not None
            else budget
        )
        alloc_amt = round(min(remaining_budget, scope_rem, ad_cap), 2)
        if alloc_amt <= 0:
            continue

        allocations.append(AllocationItem(c.ad.ad_id, c.scope.scope_id, alloc_amt))
        remaining_budget = round(remaining_budget - alloc_amt, 2)
        remaining_scope_cap[c.scope.scope_id] = round(scope_rem - alloc_amt, 2)

    total_allocated = round(sum(a.allocation_usd for a in allocations), 2)
    unallocated = round(budget - total_allocated, 2)

    # Hard budget invariant check
    if total_allocated > budget + 1e-6 or unallocated < -1e-6:
        raise AssertionError(
            f"Budget invariant violated for {request.case_id}: "
            f"allocated={total_allocated}, budget={budget}"
        )

    return AllocationPlan(
        allocations=tuple(allocations),
        total_allocated_usd=total_allocated,
        unallocated_budget_usd=unallocated,
        budget_usd=budget,
        allocation_notes=tuple(notes),
    )

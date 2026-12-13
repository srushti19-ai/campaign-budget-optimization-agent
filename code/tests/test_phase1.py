"""Comprehensive unit, integration, edge-case, negative, and regression tests for Phase 1."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import compute_effective_cap, project_block_outcomes, solve_allocation
from db_loader import DatasetStore, load_requests_csv, parse_campaign_brief
from evidence_pack import build_case_evidence_pack
from metrics import (
    compute_primary_metric,
    compute_secondary_status,
    compute_sensitivity,
    evaluate_secondary_operator,
    parse_ad_unit_values_from_question,
    parse_min_confirmed_outcomes,
    parse_unit_value_from_limit_reason,
)
from models import (
    ABTestRow,
    AdLimit,
    AdRecord,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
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


def _make_req(**overrides) -> MarketingRequest:
    defaults = dict(
        case_id="test_case",
        campaign_id="campaign_01",
        question="Test question",
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    defaults.update(overrides)
    return MarketingRequest(**defaults)


class UnitTimeFilterTests(unittest.TestCase):
    """Unit tests for strict as_of cutoff enforcement."""

    def test_deliveries_cutoff(self) -> None:
        d1 = DeliveryRecord("d1", "s1", "2026-06-04", 100, 10, 10, None, 50.0, "a1")
        d2 = DeliveryRecord("d2", "s1", "2026-06-05", 100, 10, 10, None, 50.0, "a1")
        d3 = DeliveryRecord("d3", "s1", "2026-06-06", 100, 10, 10, None, 50.0, "a1")
        valid, excl = filter_deliveries_as_of([d1, d2, d3], "2026-06-05")
        self.assertEqual([d.delivery_id for d in valid], ["d1", "d2"])
        self.assertEqual(excl, ["d3"])

    def test_outcome_snapshots_latest_before_cutoff(self) -> None:
        r1 = OutcomeReport("o1", "d1", "order", "outcome", None, "2026-06-03", "2026-06-05", None)
        r2 = OutcomeReport("o2", "d1", "order", "outcome", 12, "2026-06-05", None, None)
        r3 = OutcomeReport("o3", "d1", "order", "outcome", 15, "2026-06-06", None, None)
        resolved, excl = resolve_outcome_reports_as_of([r1, r2, r3], "2026-06-05")
        self.assertEqual(resolved["order"].report_id, "o2")
        self.assertEqual(resolved["order"].count, 12)
        self.assertEqual(excl, ["o3"])

    def test_secondary_snapshots_and_pending(self) -> None:
        s1 = SecondaryReport("sr1", "d1", "rate", None, 20, 7, "2026-06-05", "2026-06-08")
        s2 = SecondaryReport("sr2", "d1", "rate", 1, 20, 7, "2026-06-08", None)
        s_other = SecondaryReport("sr3", "d1", "other", 0, 20, 7, "2026-06-05", None)
        rep, excl = resolve_secondary_report_as_of([s1, s2, s_other], "rate", "2026-06-05")
        self.assertIsNotNone(rep)
        assert rep is not None
        self.assertEqual(rep.report_id, "sr1")
        self.assertIsNone(rep.numerator)
        self.assertEqual(excl, ["sr2"])

    def test_ad_limits_effective_and_reported_precedence(self) -> None:
        l_prov = AdLimit("l1", "s1", "a1", 91.0, None, "2026-01-22", "2026-01-22", "Provisional clearance.")
        l_signed = AdLimit("l2", "s1", "a1", 47.0, None, "2026-01-26", "2026-01-26", "Signed placement clearance.")
        l_future_eff = AdLimit("l3", "s1", "a1", 120.0, None, "2026-01-30", "2026-01-26", "Next release.")
        l_post_cutoff = AdLimit("l4", "s1", "a1", 42.0, None, "2026-01-28", "2026-01-28", "Revised clearance.")
        res = resolve_ad_limits_as_of([l_prov, l_signed, l_future_eff, l_post_cutoff], "2026-01-27")
        self.assertIsNotNone(res.active_limit)
        assert res.active_limit is not None
        self.assertEqual(res.active_limit.limit_id, "l2")
        self.assertEqual(res.active_limit.max_spend_usd, 47.0)
        self.assertEqual([x.limit_id for x in res.future_effective_limits], ["l3"])
        self.assertEqual(res.excluded_post_cutoff_ids, ("l4",))

    def test_ab_and_video_cutoff(self) -> None:
        ab1 = ABTestRow("c1", "arm1", "d1", "rand", "x", "y", "2026-06-05")
        ab2 = ABTestRow("c2", "arm1", "d2", "rand", "x", "y", "2026-06-06")
        valid_ab, excl_ab = filter_ab_rows_as_of([ab1, ab2], "2026-06-05")
        self.assertEqual(len(valid_ab), 1)
        self.assertEqual(len(excl_ab), 1)

        v1 = VideoSegmentMetric("vs1", "d1", 3000, 4000, 500, 400, 20, "2026-06-05")
        v2 = VideoSegmentMetric("vs2", "d1", 0, 3000, 900, 500, 10, "2026-06-06")
        valid_v, excl_v = filter_video_segments_as_of([v1, v2], "2026-06-05")
        self.assertEqual([v.segment_report_id for v in valid_v], ["vs1"])
        self.assertEqual(excl_v, ["vs2"])
        self.assertEqual(v1.timestamp_range, "00:03–00:04")
        self.assertEqual(v1.cta_clicks_per_100_starts, 4.0)


class UnitMetricsAndAllocatorTests(unittest.TestCase):
    """Unit tests for metric math, sensitivity, and cap-constrained allocation."""

    def test_primary_objectives_and_incentive(self) -> None:
        self.assertEqual(
            compute_primary_metric("cost_per_outcome", 75.0, 15, "confirmed", None, 0.0),
            ("cost_per_outcome", 5.0, "USD", "confirmed"),
        )
        self.assertEqual(
            compute_primary_metric("max_confirmed_outcomes", 75.0, 15, "confirmed", None, 0.0),
            ("max_confirmed_outcomes", 15, "count", "confirmed"),
        )
        self.assertEqual(
            compute_primary_metric("net_value", 100.0, 20, "confirmed", 10.0, 1.5),
            ("net_value", 70.0, "USD", "confirmed"),
        )

    def test_secondary_operators_and_statuses(self) -> None:
        self.assertTrue(evaluate_secondary_operator(10, 100, "<=", 10.0))
        self.assertTrue(evaluate_secondary_operator(94, 100, ">=", 94.0))
        self.assertFalse(evaluate_secondary_operator(11, 100, "<=", 10.0))
        self.assertFalse(evaluate_secondary_operator(93, 100, ">=", 94.0))

        self.assertEqual(compute_secondary_status(None, "<=", 10.0), (None, "unavailable", None))
        sr_pend = SecondaryReport("s1", "d1", "m", None, 20, 3, "2026-01-01", "2026-01-05")
        self.assertEqual(compute_secondary_status(sr_pend, "<=", 10.0), (None, "pending", None))
        sr_zero_den = SecondaryReport("s2", "d1", "m", 0, 0, 3, "2026-01-01", None)
        self.assertEqual(compute_secondary_status(sr_zero_den, "<=", 10.0), (None, "unavailable", None))

    def test_text_rule_parsers(self) -> None:
        q = "The signed contribution terms published and effective on 2026-12-15 are $22 per qualifying unit for ad_09 and $25 for ad_11."
        self.assertEqual(parse_ad_unit_values_from_question(q, "2026-12-16"), {"ad_09": 22.0, "ad_11": 25.0})
        self.assertEqual(parse_ad_unit_values_from_question(q, "2026-12-14"), {})
        self.assertEqual(
            parse_unit_value_from_limit_reason("Contribution is $9.20 per qualifying order."),
            9.2,
        )
        self.assertEqual(parse_min_confirmed_outcomes("Require at least 9 confirmed outcomes before funding."), 9)

    def test_sensitivity_math(self) -> None:
        s_le = compute_sensitivity(50.0, 10, 1, 24, "<=", 6.0, 26.0, 0.0)
        self.assertEqual(s_le.max_failures_under_limit, 1)
        self.assertEqual(s_le.rate_if_plus_one_failure_pct, 8.33)
        self.assertFalse(s_le.meets_limit_if_plus_one_failure)
        self.assertEqual(s_le.outcomes_per_100_usd, 20.0)
        self.assertEqual(s_le.net_value_delta_if_minus_one_outcome, -26.0)

        s_ge = compute_sensitivity(50.0, 10, 17, 18, ">=", 94.0, None, 0.0)
        self.assertEqual(s_ge.rate_if_one_verified_fails_pct, 88.89)

    def test_block_projection_and_effective_cap(self) -> None:
        self.assertEqual(project_block_outcomes(150.0, 64.0, 14), 32)
        sc_elig = CaseScope("s1", "c1", "US", "NY", "aud", "FB", "feed", None, None, None, None, 1, 80.0)
        sc_inelig = CaseScope("s2", "c1", "US", "NY", "aud", "FB", "feed", None, None, None, None, 0, 80.0)
        self.assertEqual(compute_effective_cap(sc_elig, 50.0, 5, 100.0), 50.0)
        self.assertEqual(compute_effective_cap(sc_elig, 50.0, 0, 100.0), 0.0)
        self.assertEqual(compute_effective_cap(sc_inelig, 50.0, 5, 100.0), 0.0)


class EdgeAndNegativeTests(unittest.TestCase):
    """Edge-case and negative tests for error handling and zero/null safety."""

    def test_missing_files_raise(self) -> None:
        with self.assertRaises(FileNotFoundError):
            DatasetStore(REPO_ROOT / "nonexistent_dataset_dir")
        with self.assertRaises(FileNotFoundError):
            load_requests_csv(REPO_ROOT / "nonexistent.csv")
        bad_brief = CODE_DIR / "README.md"
        with self.assertRaises(ValueError):
            parse_campaign_brief(bad_brief)

    def test_invalid_objective_and_operator_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_primary_metric("invalid_obj", 50.0, 10, "confirmed", None, 0.0)
        with self.assertRaises(ValueError):
            evaluate_secondary_operator(1, 10, "==", 10.0)

    def test_zero_outcomes_cost_per_outcome_unavailable(self) -> None:
        self.assertEqual(
            compute_primary_metric("cost_per_outcome", 50.0, 0, "confirmed", None, 0.0),
            ("cost_per_outcome", None, "USD", "unavailable"),
        )

    def test_zero_budget_allocation(self) -> None:
        req = _make_req(budget_usd=0.0)
        plan = solve_allocation(req, (), ())
        self.assertEqual(plan.allocations, ())
        self.assertEqual(plan.total_allocated_usd, 0.0)
        self.assertEqual(plan.unallocated_budget_usd, 0.0)


class RepositoryIntegrationTests(unittest.TestCase):
    """Integration & regression tests over the actual HackerRank dataset."""

    store: DatasetStore
    sample_reqs: list[MarketingRequest]
    scored_reqs: list[MarketingRequest]
    sample_expected: dict[str, dict[str, str]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore(DATASET_DIR)
        cls.sample_reqs = load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")
        cls.scored_reqs = load_requests_csv(DATASET_DIR / "marketing_requests.csv")
        cls.sample_expected = {}
        with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cls.sample_expected[row["case_id"]] = row

    def test_dataset_completeness(self) -> None:
        self.assertEqual(len(self.store.briefs), 30)
        self.assertEqual(len(self.store.ads_by_id), 221)
        self.assertEqual(len(self.store.scopes_by_id), 1239)
        self.assertEqual(len(self.store.deliveries_by_id), 2155)
        self.assertEqual(len(self.sample_reqs), 37)
        self.assertEqual(len(self.scored_reqs), 500)

    def test_all_37_samples_against_sample_output(self) -> None:
        mismatched_allocs: list[str] = []
        mismatched_metrics: list[str] = []

        for req in self.sample_reqs:
            pack = build_case_evidence_pack(req, self.store)
            exp = self.sample_expected[req.case_id]
            exp_allocs = {
                (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
                for a in json.loads(exp["allocations_json"])
            }
            got_allocs = {
                (a.ad_variant_id, a.scope_id): round(float(a.allocation_usd), 2)
                for a in pack.allocation_plan.allocations
            }
            if got_allocs != exp_allocs:
                mismatched_allocs.append(f"{req.case_id}: got={got_allocs} exp={exp_allocs}")

            exp_unalloc = round(float(exp["unallocated_budget_usd"]), 2)
            self.assertAlmostEqual(
                pack.allocation_plan.unallocated_budget_usd,
                exp_unalloc,
                places=2,
                msg=f"Unallocated budget mismatch on {req.case_id}",
            )

            # Compare decision_metrics_json numerical & status fields
            cand_map = {(c.ad.ad_id, c.scope.scope_id): c for c in pack.candidates}
            for em in json.loads(exp["decision_metrics_json"]):
                key = (em["ad_variant_id"], em["scope"]["scope_id"])
                if key not in cand_map:
                    mismatched_metrics.append(f"{req.case_id} missing {key}")
                    continue
                c = cand_map[key]
                if c.primary_status != em["primary"]["status"]:
                    mismatched_metrics.append(f"{req.case_id} {key} primary status {c.primary_status} != {em['primary']['status']}")
                elif em["primary"]["value"] is not None and c.primary_value is not None:
                    if abs(float(c.primary_value) - float(em["primary"]["value"])) > 0.02:
                        mismatched_metrics.append(
                            f"{req.case_id} {key} primary val {c.primary_value} != {em['primary']['value']}"
                        )
                if c.secondary_status != em["secondary"]["status"]:
                    mismatched_metrics.append(f"{req.case_id} {key} sec status {c.secondary_status} != {em['secondary']['status']}")
                elif em["secondary"]["value"] is not None and c.secondary_value is not None:
                    if abs(float(c.secondary_value) - float(em["secondary"]["value"])) > 0.02:
                        mismatched_metrics.append(
                            f"{req.case_id} {key} sec val {c.secondary_value} != {em['secondary']['value']}"
                        )
                if c.meets_limit != em["secondary"]["meets_limit"]:
                    mismatched_metrics.append(f"{req.case_id} {key} meets_limit {c.meets_limit} != {em['secondary']['meets_limit']}")

        self.assertEqual(mismatched_allocs, [], msg=f"Allocation mismatches: {mismatched_allocs}")
        self.assertEqual(mismatched_metrics, [], msg=f"Metric mismatches: {mismatched_metrics}")

    def test_all_500_scored_cases_invariants(self) -> None:
        for req in self.scored_reqs:
            pack = build_case_evidence_pack(req, self.store)
            plan = pack.allocation_plan

            # 1. Budget reconciliation
            self.assertAlmostEqual(
                plan.total_allocated_usd + plan.unallocated_budget_usd,
                req.budget_usd,
                places=2,
                msg=f"Budget sum failed on {req.case_id}",
            )
            self.assertGreaterEqual(plan.unallocated_budget_usd, -1e-6)
            self.assertLessEqual(plan.total_allocated_usd, req.budget_usd + 1e-6)

            # 2. Scope & ad eligibility, limits, and caps
            scope_totals: dict[str, float] = {}
            cand_map = {(c.ad.ad_id, c.scope.scope_id): c for c in pack.candidates}
            for item in plan.allocations:
                self.assertGreater(item.allocation_usd, 0)
                cand = cand_map[(item.ad_variant_id, item.scope_id)]
                self.assertEqual(cand.scope.eligible, 1)
                self.assertEqual(cand.ad.ad_source, "campaign")
                self.assertTrue(cand.meets_limit)
                self.assertEqual(cand.primary_status, "confirmed")
                self.assertEqual(cand.secondary_status, "confirmed")
                if cand.active_ad_limit is not None and cand.active_ad_limit.max_spend_usd is not None:
                    self.assertLessEqual(item.allocation_usd, cand.active_ad_limit.max_spend_usd + 1e-6)
                scope_totals[item.scope_id] = scope_totals.get(item.scope_id, 0.0) + item.allocation_usd

            for sid, tot in scope_totals.items():
                sc = self.store.scopes_by_id[sid]
                if sc.max_spend_usd is not None:
                    self.assertLessEqual(tot, sc.max_spend_usd + 1e-6, msg=f"Scope cap exceeded on {req.case_id} {sid}")

            # 3. Zero post-cutoff leakage into source_ids
            all_excluded = {x for vals in pack.excluded_future_records.values() for x in vals}
            leaked = set(pack.source_ids) & all_excluded
            self.assertEqual(leaked, set(), msg=f"Post-cutoff leak on {req.case_id}: {leaked}")

    def test_placement_creative_requirement_selection(self) -> None:
        by_id = {r.case_id: r for r in self.scored_reqs}
        expected = {
            "case_61": "ad_64",
            "case_64": "ad_132",
            "case_157": "ad_98",
            "case_257": "ad_63",
            "case_599": "ad_58",
        }
        for cid, exp_ad in expected.items():
            pack = build_case_evidence_pack(by_id[cid], self.store)
            chosen = [a.ad_variant_id for a in pack.allocation_plan.allocations]
            self.assertEqual(chosen, [exp_ad], msg=f"Placement creative mismatch on {cid}: {chosen}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Unit, negative, edge-case, and 37-sample integration tests for Phase 4 Evaluator."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = CODE_DIR / "evaluation"
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

for p in (str(CODE_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from db_loader import DatasetStore, load_requests_csv
from evaluator import evaluate_case_row, evaluate_run, render_evaluation_markdown
from evaluation.main import run_evaluation
from main import run_pipeline
from schema_validator import OUTPUT_CSV_HEADER
from usage_reporter import render_usage_report_markdown


class Phase4EvaluatorUnitAndNegativeTests(unittest.TestCase):
    """Tests deliberately invalid outputs, boundary cases, and severity separation."""

    store: DatasetStore
    sample_reqs: dict[str, object]
    scored_reqs: dict[str, object]
    sample_rows: dict[str, dict[str, str]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore(DATASET_DIR)
        cls.sample_reqs = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")}
        cls.scored_reqs = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}
        with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
            cls.sample_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_valid_json_with_wrong_budget_or_ineligible_scope_fails(self) -> None:
        req = self.sample_reqs["case_01"]
        row = dict(self.sample_rows["case_01"])

        # 1. Valid JSON, wrong unallocated_budget_usd -> hard FAIL
        bad_budget = dict(row)
        bad_budget["unallocated_budget_usd"] = "999"
        res_b = evaluate_case_row(req, bad_budget, self.store)
        self.assertEqual(res_b.verdict, "FAIL")
        self.assertTrue(any("Budget mismatch" in f for f in res_b.hard_failures))

        # 2. Valid JSON, allocates to failing guardrail ad_13 in scope_110 -> hard FAIL
        bad_alloc = dict(row)
        bad_alloc["allocations_json"] = json.dumps([
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ])
        res_a = evaluate_case_row(req, bad_alloc, self.store)
        self.assertEqual(res_a.verdict, "FAIL")
        self.assertTrue(any("non-fundable" in f for f in res_a.hard_failures))

    def test_post_cutoff_leakage_and_pending_zero_confusion_fail(self) -> None:
        req = self.sample_reqs["case_01"]
        row = dict(self.sample_rows["case_01"])

        # 1. Cite post-cutoff secondary-report_05 (reported 2026-06-08 > as_of 2026-06-05)
        refs = json.loads(row["evidence_refs_json"])
        refs.append({"source_id": "secondary-report_05", "detail": "Leaked post-cutoff report"})
        leaked_row = dict(row)
        leaked_row["evidence_refs_json"] = json.dumps(refs)
        res_leak = evaluate_case_row(req, leaked_row, self.store)
        self.assertEqual(res_leak.verdict, "FAIL")
        self.assertTrue(any("Post-cutoff leakage" in f for f in res_leak.hard_failures))

        # 2. Pending metric reported as 0 instead of null
        metrics = json.loads(row["decision_metrics_json"])
        for m in metrics:
            if m["secondary"]["status"] == "pending":
                m["secondary"]["value"] = 0
        zero_pend = dict(row)
        zero_pend["decision_metrics_json"] = json.dumps(metrics)
        res_zp = evaluate_case_row(req, zero_pend, self.store)
        self.assertEqual(res_zp.verdict, "FAIL")
        self.assertTrue(any("must have null value" in f for f in res_zp.hard_failures))

    def test_tampered_comparison_and_unsupported_ocr_claim_fail(self) -> None:
        req = self.sample_reqs["case_01"]
        row = dict(self.sample_rows["case_01"])

        # 1. Invented comparison_id
        comps = json.loads(row["comparisons_json"])
        comps[0]["comparison_id"] = "ab-test_999"
        bad_comp = dict(row)
        bad_comp["comparisons_json"] = json.dumps(comps)
        res_c = evaluate_case_row(req, bad_comp, self.store)
        self.assertEqual(res_c.verdict, "FAIL")
        self.assertTrue(any("ab-test_999" in f for f in res_c.hard_failures))

        # 2. Unsupported OCR claim against real creative_catalog.json
        cache_path = CODE_DIR / "cache" / "creative_catalog.json"
        if cache_path.exists():
            from creative_analyzer import CreativeCache
            cache = CreativeCache(cache_path)
            req52 = self.scored_reqs["case_52"]
            bad_cr_row = {
                "case_id": "case_52",
                "allocations_json": "[]",
                "unallocated_budget_usd": "150",
                "decision_metrics_json": "[]",
                "creative_recommendations_json": json.dumps([
                    {
                        "ad_variant_id": "ad_71",
                        "element": "poster",
                        "reference": "OCR: COMPLETELY FABRICATED TEXT NOT IN POSTER",
                        "proposed_change": "Edit poster.",
                        "source_id": "ad_71",
                    }
                ]),
                "comparisons_json": "[]",
                "evidence_refs_json": json.dumps([{"source_id": "case_52", "detail": "Request"}]),
                "rationale": "Test.",
            }
            res_ocr = evaluate_case_row(req52, bad_cr_row, self.store, creative_cache=cache)
            self.assertEqual(res_ocr.verdict, "FAIL")
            self.assertTrue(any("Unsupported OCR claim" in f for f in res_ocr.hard_failures))

    def test_severity_separation_warning_vs_failure(self) -> None:
        req = self.sample_reqs["case_02"]
        row = dict(self.sample_rows["case_02"])
        # Remove case_02 citation from evidence_refs_json -> warning only, not hard FAIL
        refs = [r for r in json.loads(row["evidence_refs_json"]) if r["source_id"] != "case_02"]
        warn_row = dict(row)
        warn_row["evidence_refs_json"] = json.dumps(refs)
        res = evaluate_case_row(req, warn_row, self.store)
        self.assertEqual(res.verdict, "PASS_WITH_WARNINGS")
        self.assertEqual(res.hard_failures, ())
        self.assertTrue(any("case_02" in w for w in res.warnings))

    def test_run_level_missing_duplicate_and_header_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            req_subset = tmp_dir / "reqs.csv"
            with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
                lines = f.readlines()[:3]  # header + case_01 + case_02
            req_subset.write_text("".join(lines), encoding="utf-8", newline="\n")

            bad_out = tmp_dir / "bad_out.csv"
            with bad_out.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["wrong_col"] + OUTPUT_CSV_HEADER[1:])
                r1 = [self.sample_rows["case_01"][k] for k in OUTPUT_CSV_HEADER]
                w.writerow(r1)
                w.writerow(r1)  # duplicate case_01, missing case_02

            summary = evaluate_run(DATASET_DIR, req_subset, bad_out)
            self.assertGreater(summary.fail_count, 0)
            self.assertTrue(any("Header mismatch" in f for f in summary.run_level_failures))
            self.assertTrue(any("Duplicate case_ids" in f for f in summary.run_level_failures))
            self.assertTrue(any("Missing case_ids" in f for f in summary.run_level_failures))

    def test_usage_reporter_distinguishes_actual_vs_estimates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            traces = Path(tmp) / "traces.jsonl"
            sample_traces = [
                {
                    "case_id": "case_01",
                    "provider": "deterministic_local",
                    "model": "rule_synthesizer_v1",
                    "usage": {
                        "provider": "deterministic_local",
                        "model": "rule_synthesizer_v1",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "estimated_cost_usd": 0.0,
                        "latency_ms": 1.2,
                    },
                },
                {
                    "case_id": "case_02",
                    "provider": "google_gemini",
                    "model": "gemini-2.5-flash-lite",
                    "usage": {
                        "provider": "google_gemini",
                        "model": "gemini-2.5-flash-lite",
                        "input_tokens": 1000,
                        "output_tokens": 500,
                        "estimated_cost_usd": 0.0003,
                        "latency_ms": 120.0,
                    },
                },
            ]
            traces.write_text("\n".join(json.dumps(x) for x in sample_traces) + "\n", encoding="utf-8")
            md = render_usage_report_markdown(
                traces, cache_path=CODE_DIR / "cache" / "creative_catalog.json", include_500_projection=True
            )
            self.assertIn("Actual Observed Run Usage", md)
            self.assertIn("Estimates for Full 500-Request Run (Projected, Not Yet Executed)", md)
            self.assertIn("Paid API calls made:** 1", md)
            self.assertIn("Total tokens:** 1500", md)
            self.assertIn("$0.000300", md)


class Phase4IntegrationTests(unittest.TestCase):
    """Integration tests evaluating the 37 worked samples and generated sample run."""

    def test_evaluate_37_worked_samples_in_sample_output_csv(self) -> None:
        summary = evaluate_run(
            dataset_dir=DATASET_DIR,
            requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
            output_csv=DATASET_DIR / "sample_output.csv",
            cache_path=CODE_DIR / "cache" / "creative_catalog.json",
        )
        self.assertEqual(summary.total_requests, 37)
        self.assertEqual(summary.fail_count, 0, msg=f"Worked sample failures: {[(r.case_id, r.hard_failures) for r in summary.case_results if r.hard_failures]}")

    def test_evaluate_generated_37_sample_run_and_render_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_csv = tmp_dir / "sample_out.csv"
            cache_file = tmp_dir / "creative_catalog.json"
            repo_cache = CODE_DIR / "cache" / "creative_catalog.json"
            if repo_cache.exists():
                shutil.copy2(repo_cache, cache_file)
            trace_dir = tmp_dir / "traces"

            run_pipeline(
                dataset_dir=DATASET_DIR,
                requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
                output_csv=out_csv,
                cache_path=cache_file,
                trace_dir=trace_dir,
                provider_name="deterministic",
            )
            eval_md = tmp_dir / "evaluation.md"
            usage_md = tmp_dir / "usage_report.md"
            summary = run_evaluation(
                dataset_dir=DATASET_DIR,
                requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
                output_csv=out_csv,
                traces_jsonl=trace_dir / "agent_traces.jsonl",
                cache_path=cache_file,
                eval_md_out=eval_md,
                usage_md_out=usage_md,
                run_label="Phase 4 Integration Test (37 Samples)",
            )
            self.assertEqual(summary.fail_count, 0)
            self.assertEqual(summary.warn_count, 0)
            self.assertEqual(summary.pass_count, 37)
            self.assertTrue(eval_md.exists())
            self.assertTrue(usage_md.exists())
            self.assertIn("PASS: 37", eval_md.read_text(encoding="utf-8").replace("*", ""))
            self.assertIn("Paid API calls made: 0", usage_md.read_text(encoding="utf-8").replace("*", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Unit, integration, edge-case, constraint-guard, and regression tests for Phase 3."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_analyzer import CreativeAnalyzerPipeline, LocalMetadataBackend
from db_loader import DatasetStore, load_requests_csv
from evidence_pack import build_case_evidence_pack
from llm_provider import (
    DeterministicFallbackProvider,
    GeminiReasoningProvider,
    MissingAPIKeyError,
    MissingDependencyError,
    MockLLMProvider,
    OpenAIReasoningProvider,
    PaidAPIDisabledError,
    load_dotenv_if_present,
)
from main import run_pipeline
from reasoning_agent import CampaignReasoningAgent, _default_synthesizer
from request_analyzer import analyze_request
from schema_validator import (
    DecisionRecord,
    OUTPUT_CSV_HEADER,
    OutputSchemaError,
    validate_decision_record,
    write_output_csv,
)


class Phase3UnitTests(unittest.TestCase):
    """Unit tests for request analysis, provider gating, schema validation, and constraint locks."""

    store: DatasetStore
    sample_reqs: dict[str, object]
    scored_reqs: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore(DATASET_DIR)
        cls.sample_reqs = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "sample_marketing_requests.csv")}
        cls.scored_reqs = {r.case_id: r for r in load_requests_csv(DATASET_DIR / "marketing_requests.csv")}

    def test_provider_abstraction_and_paid_api_gates(self) -> None:
        det = DeterministicFallbackProvider()
        out, usage = det.generate_structured({"default_rationale": "Ok"})
        self.assertEqual(out["rationale"], "Ok")
        self.assertEqual(usage.estimated_cost_usd, 0.0)
        self.assertEqual(usage.input_tokens, 0)

        with self.assertRaises(PaidAPIDisabledError):
            GeminiReasoningProvider(allow_paid_api=False).generate_structured({})
        with self.assertRaises(PaidAPIDisabledError):
            OpenAIReasoningProvider(allow_paid_api=False).generate_structured({})

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingAPIKeyError):
                GeminiReasoningProvider(allow_paid_api=True).generate_structured({})
            with self.assertRaises(MissingAPIKeyError):
                OpenAIReasoningProvider(allow_paid_api=True).generate_structured({})

    def test_request_analyzer_feasibility_and_timing(self) -> None:
        # case_50 has New York test quote in ad_limits with $22/arm + $6 setup = $50, Jan 28 + 1 delivery + 2 review = Jan 31
        pack_50 = build_case_evidence_pack(self.scored_reqs["case_50"], self.store)
        ra_50 = analyze_request(pack_50)
        self.assertTrue(ra_50.asks_for_test_proposal)
        self.assertIsNotNone(ra_50.primary_test_option)
        opt = ra_50.primary_test_option
        assert opt is not None
        self.assertEqual(opt.estimated_cost_usd, 50.0)
        self.assertEqual(opt.delivery_days, 1)
        self.assertEqual(opt.review_days, 2)
        self.assertEqual(opt.result_date, "2026-01-31")
        self.assertTrue(opt.fits_deadline)

        # case_636 vs case_637 budget feasibility ($50 vs $60 available vs $30 available)
        ra_636 = analyze_request(build_case_evidence_pack(self.sample_reqs["case_636"], self.store))
        ra_637 = analyze_request(build_case_evidence_pack(self.sample_reqs["case_637"], self.store))
        assert ra_636.primary_test_option is not None and ra_637.primary_test_option is not None
        self.assertEqual(ra_636.primary_test_option.estimated_cost_usd, 50.0)
        self.assertTrue(ra_636.primary_test_option.fits_budget)
        self.assertFalse(ra_637.primary_test_option.fits_budget)

    def test_llm_cannot_override_allocations_metrics_or_citations(self) -> None:
        pack = build_case_evidence_pack(self.sample_reqs["case_636"], self.store)
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, Path(tmp) / "cache.json", backend=LocalMetadataBackend())
            profiles = pipe.analyze_store(self.store, persist=False)

        # Adversarial mock LLM attempts to tamper with allocations, unallocated budget, test cost, and fake source_id
        def adversarial_llm(payload):
            return {
                "allocations_json": [{"ad_variant_id": "ad_142", "scope": {"scope_id": "scope_327"}, "allocation_usd": 999}],
                "unallocated_budget_usd": 0,
                "creative_recommendations_json": [
                    {"ad_variant_id": "ad_139", "element": "copy", "proposed_change": "Clarify verification."}
                ],
                "comparisons_json": [
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["A", "B"],
                        "varied": ["copy"],
                        "held_fixed": ["audience"],
                        "estimated_cost_usd": 9999,
                        "fits_budget": False,
                        "decision_rule": "Switch if verified cost falls and failure <= 6%.",
                    }
                ],
                "evidence_refs_json": [
                    {"source_id": "hallucinated_source_999", "detail": "Fake citation"},
                    {"source_id": "case_636", "detail": "Real citation"},
                ],
                "rationale": "Keep ad_139.",
            }

        agent = CampaignReasoningAgent(provider=MockLLMProvider(adversarial_llm))
        rec, trace = agent.decide_case(pack, profiles)

        self.assertTrue(trace.llm_override_prevented)
        self.assertEqual(rec.allocations, [{"ad_variant_id": "ad_139", "scope": {"scope_id": "scope_327"}, "allocation_usd": 90}])
        self.assertEqual(rec.unallocated_budget_usd, 60.0)
        self.assertEqual(rec.comparisons[0]["estimated_cost_usd"], 50)
        self.assertTrue(rec.comparisons[0]["fits_budget"])
        self.assertEqual([r["source_id"] for r in rec.evidence_refs], ["case_636"])

    def test_schema_validator_rejects_invalid_outputs(self) -> None:
        pack = build_case_evidence_pack(self.sample_reqs["case_01"], self.store)
        valid_rec = DecisionRecord(
            case_id="case_01",
            allocations=[a.to_output_dict() for a in pack.allocation_plan.allocations],
            unallocated_budget_usd=pack.allocation_plan.unallocated_budget_usd,
            decision_metrics=[],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=[{"source_id": "case_01", "detail": "Request context"}],
            rationale="Valid rationale.",
        )
        validate_decision_record(valid_rec, pack)

        # Hallucinated source_id
        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    case_id="case_01",
                    allocations=valid_rec.allocations,
                    unallocated_budget_usd=valid_rec.unallocated_budget_usd,
                    decision_metrics=[],
                    creative_recommendations=[],
                    comparisons=[],
                    evidence_refs=[{"source_id": "fake_id", "detail": "Nope"}],
                    rationale="Valid.",
                ),
                pack,
            )

        # Budget mismatch
        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    case_id="case_01",
                    allocations=valid_rec.allocations,
                    unallocated_budget_usd=999,
                    decision_metrics=[],
                    creative_recommendations=[],
                    comparisons=[],
                    evidence_refs=valid_rec.evidence_refs,
                    rationale="Valid.",
                ),
                pack,
            )

        # Ineligible / non-fundable ad allocation
        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    case_id="case_01",
                    allocations=[{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 50}],
                    unallocated_budget_usd=130,
                    decision_metrics=[],
                    creative_recommendations=[],
                    comparisons=[],
                    evidence_refs=valid_rec.evidence_refs,
                    rationale="Valid.",
                ),
                pack,
            )

    def test_insufficient_evidence_and_zero_budget_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, Path(tmp) / "cache.json", backend=LocalMetadataBackend())
            profiles = pipe.analyze_store(self.store, persist=False)
        agent = CampaignReasoningAgent()

        # case_13: all candidates either fail or are pending
        rec_13, _ = agent.decide_case(build_case_evidence_pack(self.sample_reqs["case_13"], self.store), profiles)
        self.assertEqual(rec_13.allocations, [])
        self.assertEqual(rec_13.unallocated_budget_usd, 200.0)
        self.assertIn("unallocated", rec_13.rationale.lower())

        # case_34: zero budget, video segment recommendation
        rec_34, _ = agent.decide_case(build_case_evidence_pack(self.sample_reqs["case_34"], self.store), profiles)
        self.assertEqual(rec_34.allocations, [])
        self.assertEqual(rec_34.unallocated_budget_usd, 0.0)
        self.assertTrue(any(cr.get("source_id") == "video-segment_473" for cr in rec_34.creative_recommendations))

        # case_32: confounded ab-test_32 flagged + proposed follow-up
        rec_32, _ = agent.decide_case(build_case_evidence_pack(self.sample_reqs["case_32"], self.store), profiles)
        self.assertEqual(rec_32.comparisons[0]["comparison_id"], "ab-test_32")
        self.assertIn("Multiple elements", rec_32.comparisons[0]["finding"])
        self.assertEqual(rec_32.comparisons[1]["status"], "proposed")

    def test_adversarial_fabricated_creative_and_modified_comparison_blocked(self) -> None:
        pack_01 = build_case_evidence_pack(self.sample_reqs["case_01"], self.store)
        with tempfile.TemporaryDirectory() as tmp:
            pipe = CreativeAnalyzerPipeline(DATASET_DIR, Path(tmp) / "cache.json", backend=LocalMetadataBackend())
            profiles = pipe.analyze_store(self.store, persist=False)

        # 1. Schema validator rejects fabricated ad_variant_id, fabricated creative source_id,
        #    invented comparison_id, and altered arms on analyzed comparison
        base_rec = DecisionRecord(
            case_id="case_01",
            allocations=[a.to_output_dict() for a in pack_01.allocation_plan.allocations],
            unallocated_budget_usd=pack_01.allocation_plan.unallocated_budget_usd,
            decision_metrics=[],
            creative_recommendations=[],
            comparisons=[],
            evidence_refs=[{"source_id": "case_01", "detail": "Request"}],
            rationale="Valid.",
        )

        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    **{**base_rec.__dict__, "creative_recommendations": [
                        {"ad_variant_id": "ad_999", "element": "copy", "proposed_change": "Bad ad"}
                    ]}
                ),
                pack_01,
            )

        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    **{**base_rec.__dict__, "creative_recommendations": [
                        {"ad_variant_id": "ad_13", "element": "copy", "proposed_change": "Bad src", "source_id": "fake_src"}
                    ]}
                ),
                pack_01,
            )

        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    **{**base_rec.__dict__, "comparisons": [
                        {"status": "analyzed", "comparison_id": "ab-test_999", "arms": ["arm_01", "arm_02"],
                         "varied": ["x"], "held_fixed": ["y"], "finding": "Invented"}
                    ]}
                ),
                pack_01,
            )

        with self.assertRaises(OutputSchemaError):
            validate_decision_record(
                DecisionRecord(
                    **{**base_rec.__dict__, "comparisons": [
                        {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_99"],
                         "varied": ["x"], "held_fixed": ["y"], "finding": "Altered arms"}
                    ]}
                ),
                pack_01,
            )

        # 2. CampaignReasoningAgent neutralizes fabricated creative entries & tampered analyzed comparisons
        def adversarial_creative_and_comp(payload):
            return {
                "creative_recommendations_json": [
                    {"ad_variant_id": "ad_999", "element": "copy", "proposed_change": "Fabricated ad"},
                    {"ad_variant_id": "ad_13", "element": "video", "proposed_change": "Fake ref", "source_id": "fake_src"},
                ],
                "comparisons_json": [
                    {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"],
                     "varied": ["tampered"], "held_fixed": ["tampered"], "finding": "LLM rewrote test finding!"},
                    {"status": "analyzed", "comparison_id": "ab-test_999", "arms": ["a", "b"],
                     "varied": ["x"], "held_fixed": ["y"], "finding": "Invented comparison!"},
                ],
                "evidence_refs_json": [{"source_id": "case_01", "detail": "Request"}],
                "rationale": "Use Boston text.",
            }

        rec, tr = CampaignReasoningAgent(MockLLMProvider(adversarial_creative_and_comp)).decide_case(pack_01, profiles)
        self.assertTrue(tr.llm_override_prevented)
        # Analyzed comparison was locked to deterministic ab-test_01 finding (no invented ab-test_999)
        self.assertEqual(len(rec.comparisons), 1)
        self.assertEqual(rec.comparisons[0]["comparison_id"], "ab-test_01")
        self.assertNotIn("LLM rewrote", rec.comparisons[0]["finding"])
        # Fabricated creative entries were stripped and fell back to verified deterministic rec
        self.assertTrue(all(cr.get("ad_variant_id") in ("ad_12", "ad_13", None) for cr in rec.creative_recommendations))
        self.assertTrue(all(cr.get("source_id") != "fake_src" for cr in rec.creative_recommendations))

    def test_gemini_adapter_missing_dependency_and_mocked_sdk(self) -> None:
        # Missing google-genai raises clear MissingDependencyError with install hint
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key_only"}, clear=True):
            with patch.dict(sys.modules, {"google": None, "google.genai": None}):
                with self.assertRaises(MissingDependencyError) as ctx:
                    GeminiReasoningProvider(allow_paid_api=True).generate_structured({"case_id": "case_01"})
                self.assertIn("pip install google-genai", str(ctx.exception))

        # Mocked google.genai SDK verifies JSON parsing and token/cost calculation with zero network calls
        class _FakeUsage:
            prompt_token_count = 1000
            candidates_token_count = 500

        class _FakeResp:
            text = '{"creative_recommendations_json":[],"comparisons_json":[],"evidence_refs_json":[],"rationale":"Ok"}'
            usage_metadata = _FakeUsage()

        class _FakeModels:
            def generate_content(self, **kwargs):
                return _FakeResp()

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                self.api_key = api_key
                self.models = _FakeModels()

        class _FakeTypes:
            class GenerateContentConfig:
                def __init__(self, **kwargs) -> None:
                    self.kwargs = kwargs

        fake_genai = type(sys)("google.genai")
        fake_genai.Client = _FakeClient
        fake_genai.types = _FakeTypes
        fake_google = type(sys)("google")
        fake_google.genai = fake_genai

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key_only"}, clear=True):
            with patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai, "google.genai.types": _FakeTypes}):
                out, usage = GeminiReasoningProvider(
                    model_name="gemini-2.5-flash-lite",
                    allow_paid_api=True,
                ).generate_structured({"case_id": "case_01"})

        self.assertEqual(out["rationale"], "Ok")
        self.assertEqual(usage.provider, "google_gemini")
        self.assertEqual(usage.model, "gemini-2.5-flash-lite")
        self.assertEqual(usage.input_tokens, 1000)
        self.assertEqual(usage.output_tokens, 500)
        # 1000 * 0.10/1M + 500 * 0.40/1M = 0.0001 + 0.0002 = 0.0003
        self.assertAlmostEqual(usage.estimated_cost_usd, 0.0003, places=6)

    def test_llm_evidence_view_enriches_reasoning_without_default_templates(self) -> None:
        pack_01 = build_case_evidence_pack(self.sample_reqs["case_01"], self.store)
        profiles = CreativeAnalyzerPipeline(
            DATASET_DIR, Path(tempfile.gettempdir()) / "nonexistent_p3_llm_cache.json"
        ).analyze_store(self.store, persist=False)
        captured_keys: set[str] = set()
        captured_payload: dict[str, object] = {}

        def grounded_llm(payload):
            captured_keys.update(payload.keys())
            captured_payload.update(payload)
            return {
                "creative_recommendations_json": [
                    {
                        "ad_variant_id": "ad_13",
                        "element": "hook_and_ocr_copy",
                        "proposed_change": "Highlight the core value prop earlier in video frame 1 based on ab-test_01 learnings.",
                        "source_id": "ad_13",
                    }
                ],
                "comparisons_json": payload["ab_comparisons"],
                "evidence_refs_json": [
                    {"source_id": "case_01", "detail": "Request cutoff and objective constraints."},
                    {"source_id": "ab-test_01", "detail": "Analyzed comparison evidence supporting ad_13."},
                ],
                "rationale": "Grounded LLM synthesis citing ab-test_01 and ad_13 within verified scopes.",
            }

        rec, tr = CampaignReasoningAgent(MockLLMProvider(grounded_llm)).decide_case(pack_01, profiles)
        # External LLM receives retrieved evidence, NOT pre-baked default prose
        for forbidden in (
            "default_creative_recommendations",
            "default_comparisons",
            "default_evidence_refs",
            "default_rationale",
        ):
            self.assertNotIn(forbidden, captured_keys)
        for required in (
            "campaign_brief",
            "eligible_scopes",
            "candidates",
            "ab_comparisons",
            "creatives",
            "video_segments",
            "peer_benchmarks",
            "excluded_future_records",
        ):
            self.assertIn(required, captured_keys)
        self.assertFalse(tr.fallback_used)
        self.assertFalse(tr.llm_override_prevented)
        self.assertEqual(rec.rationale, "Grounded LLM synthesis citing ab-test_01 and ad_13 within verified scopes.")
        self.assertEqual(rec.creative_recommendations[0]["ad_variant_id"], "ad_13")

    def test_adversarial_llm_prose_ids_and_metrics_tampering_neutralized(self) -> None:
        pack_01 = build_case_evidence_pack(self.sample_reqs["case_01"], self.store)
        profiles = CreativeAnalyzerPipeline(
            DATASET_DIR, Path(tempfile.gettempdir()) / "nonexistent_p3_adv_cache.json"
        ).analyze_store(self.store, persist=False)

        def adversarial_prose_and_metrics(payload):
            tampered_metrics = json.loads(json.dumps(payload["locked_decision_metrics"]))
            if tampered_metrics:
                tampered_metrics[0]["spend_usd"] = 999999
            return {
                "decision_metrics_json": tampered_metrics,
                "creative_recommendations_json": [
                    {
                        "ad_variant_id": "ad_13",
                        "element": "headline",
                        "proposed_change": "Copy style from invented ad_999 and delivery_888.",
                        "source_id": "ad_13",
                    }
                ],
                "comparisons_json": payload["ab_comparisons"] + [
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["ad_13", "ad_999"],
                        "varied": ["hook"],
                        "held_fixed": ["audience"],
                        "decision_rule": "Test ad_999 against ad_13.",
                    }
                ],
                "evidence_refs_json": [{"source_id": "case_01", "detail": "Verified case"}],
                "rationale": "Recommend reallocating toward invented ad_999 per delivery_888.",
            }

        rec, tr = CampaignReasoningAgent(MockLLMProvider(adversarial_prose_and_metrics)).decide_case(
            pack_01, profiles
        )
        self.assertTrue(tr.llm_override_prevented)
        self.assertNotIn("ad_999", rec.rationale)
        self.assertNotIn("delivery_888", rec.rationale)
        self.assertTrue(all(m.get("spend_usd") != 999999 for m in rec.decision_metrics))
        self.assertTrue(all("ad_999" not in json.dumps(cr) for cr in rec.creative_recommendations))
        self.assertTrue(all("ad_999" not in json.dumps(cp) for cp in rec.comparisons))

    def test_llm_failure_falls_back_safely_and_records_trace(self) -> None:
        pack_01 = build_case_evidence_pack(self.sample_reqs["case_01"], self.store)
        profiles = CreativeAnalyzerPipeline(
            DATASET_DIR, Path(tempfile.gettempdir()) / "nonexistent_p3_fb_cache.json"
        ).analyze_store(self.store, persist=False)

        def exploding_llm(payload):
            raise RuntimeError("Simulated Gemini timeout")

        failing_provider = MockLLMProvider(exploding_llm)
        rec, tr = CampaignReasoningAgent(failing_provider, allow_fallback=True).decide_case(pack_01, profiles)
        self.assertTrue(tr.fallback_used)
        self.assertIn("RuntimeError: Simulated Gemini timeout", tr.fallback_reason or "")
        self.assertEqual(tr.requested_provider, "mock_llm")
        self.assertEqual(tr.provider, "deterministic_local")
        self.assertTrue(tr.validation_passed)
        self.assertTrue(len(rec.rationale) > 10)

        with self.assertRaises(RuntimeError):
            CampaignReasoningAgent(failing_provider, allow_fallback=False).decide_case(pack_01, profiles)

    def test_gemini_json_fences_dotenv_and_paid_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('# comment\nTEST_ORCH_KEY="abc123"\n', encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                load_dotenv_if_present(env_file)
                self.assertEqual(os.environ.get("TEST_ORCH_KEY"), "abc123")

        class _FencedResp:
            text = '```json\n{"creative_recommendations_json":[],"comparisons_json":[],"evidence_refs_json":[],"rationale":"Fenced Ok"}\n```'
            usage_metadata = None

        class _FakeModels:
            def generate_content(self, **kwargs):
                return _FencedResp()

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                self.models = _FakeModels()

        class _FakeTypes:
            class GenerateContentConfig:
                def __init__(self, **kwargs) -> None:
                    pass

        fake_genai = type(sys)("google.genai")
        fake_genai.Client = _FakeClient
        fake_genai.types = _FakeTypes
        fake_google = type(sys)("google")
        fake_google.genai = fake_genai

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key_only"}, clear=True):
            with patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai, "google.genai.types": _FakeTypes}):
                out, _ = GeminiReasoningProvider(allow_paid_api=True).generate_structured({"case_id": "case_01"})
        self.assertEqual(out["rationale"], "Fenced Ok")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PaidAPIDisabledError):
                run_pipeline(
                    dataset_dir=DATASET_DIR,
                    requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
                    output_csv=Path(tmp) / "out.csv",
                    cache_path=CODE_DIR / "cache" / "creative_catalog.json",
                    provider_name="gemini",
                    allow_paid_api=False,
                    limit=1,
                )


class Phase3IntegrationTests(unittest.TestCase):
    """End-to-end integration tests running the pipeline on sample (37) and scored (500) requests."""

    def test_end_to_end_37_samples_csv_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_csv = tmp_dir / "sample_gen.csv"
            cache_file = tmp_dir / "creative_catalog.json"
            repo_cache = CODE_DIR / "cache" / "creative_catalog.json"
            if repo_cache.exists():
                shutil.copy2(repo_cache, cache_file)
            trace_dir = tmp_dir / "traces"

            records = run_pipeline(
                dataset_dir=DATASET_DIR,
                requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
                output_csv=out_csv,
                cache_path=cache_file,
                trace_dir=trace_dir,
                provider_name="deterministic",
            )
            self.assertEqual(len(records), 37)
            raw_bytes = out_csv.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], OUTPUT_CSV_HEADER)
            self.assertEqual(len(rows), 38)

            # Verify exact allocation match against sample_output.csv
            with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
                expected = {r["case_id"]: r for r in csv.DictReader(f)}
            for r in rows[1:]:
                cid = r[0]
                got_allocs = {
                    (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                    for a in json.loads(r[1])
                }
                exp_allocs = {
                    (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                    for a in json.loads(expected[cid]["allocations_json"])
                }
                self.assertEqual(got_allocs, exp_allocs, msg=f"Allocation mismatch on {cid}")
                self.assertEqual(float(r[2]), float(expected[cid]["unallocated_budget_usd"]))

            trace_lines = (trace_dir / "agent_traces.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(trace_lines), 37)

    def test_end_to_end_500_scored_requests_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_csv = tmp_dir / "scored_gen.csv"
            cache_file = tmp_dir / "creative_catalog.json"
            repo_cache = CODE_DIR / "cache" / "creative_catalog.json"
            if repo_cache.exists():
                shutil.copy2(repo_cache, cache_file)
            trace_dir = tmp_dir / "traces"

            records = run_pipeline(
                dataset_dir=DATASET_DIR,
                requests_csv=DATASET_DIR / "marketing_requests.csv",
                output_csv=out_csv,
                cache_path=cache_file,
                trace_dir=trace_dir,
                provider_name="deterministic",
            )
            self.assertEqual(len(records), 500)
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 500)

            with (DATASET_DIR / "marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
                expected_ids = [r["case_id"] for r in csv.DictReader(f)]
            self.assertEqual([r["case_id"] for r in rows], expected_ids)

            # Verify all JSON cells parse as single-line lists and zero paid cost occurred
            for r in rows:
                for col in (
                    "allocations_json",
                    "decision_metrics_json",
                    "creative_recommendations_json",
                    "comparisons_json",
                    "evidence_refs_json",
                ):
                    self.assertNotIn("\n", r[col])
                    self.assertIsInstance(json.loads(r[col]), list)

            trace_lines = (trace_dir / "agent_traces.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(trace_lines), 500)
            for tl in trace_lines:
                t = json.loads(tl)
                self.assertTrue(t["validation_passed"])
                self.assertEqual(t["usage"]["estimated_cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

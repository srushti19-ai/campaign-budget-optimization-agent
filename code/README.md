# Are the Campaigns Working? — Solution Code

Complete runnable solution, creative intelligence pipeline, evaluator, and test suite for **HackerRank Orchestrate · December 2026**.

## 1. Windows Environment Setup & Dependencies

- **Tested Environment:** Windows 10/11, Python `3.14.11`, SQLite `3.50.4`, `.venv` virtual environment.
- **Core Runtime Dependencies:** **None required beyond the Python standard library** (`sqlite3`, `csv`, `json`, `dataclasses`, `pathlib`, `unittest`) plus built-in Windows capabilities (`PowerShell` + `.NET System.Drawing`, `Windows.Media.Ocr` `en-GB`, and Windows Media Foundation `mfplat.dll` / `mfreadwrite.dll`).
- **Virtual Environment Setup (if creating fresh `.venv`):**

```powershell
python -m venv .venv
```

- **Dependency Installation (Optional Live Gemini API Only):**
  The default offline pipeline (`deterministic_local`) requires **no** `pip install` (`code/requirements.txt` documents this with `google-genai` commented out so offline setups install nothing). If you explicitly want to enable optional live Gemini reasoning via `--provider gemini --allow-paid-api`, install `google-genai` and set `GEMINI_API_KEY` in your environment or `.env` (see `code/.env.example`):

```powershell
.venv\Scripts\python.exe -m pip install google-genai
```

*(Note: If PowerShell script activation is restricted on Windows, invoke `.venv\Scripts\python.exe` directly.)*

## 2. Reproduction Commands

Run all commands from the repository root (`hackerrank-orchestrate-december26-main/`):

- **Generate `output.csv` (500 scored requests, default `deterministic_local` mode) and `code/evaluation/traces/agent_traces.jsonl`:**

```powershell
.venv\Scripts\python.exe code/main.py
```

- **Optional Live Gemini Mode (Disabled by Default; Requires Installed `google-genai` and `GEMINI_API_KEY`):**

```powershell
.venv\Scripts\python.exe code/main.py --provider gemini --gemini-model gemini-2.5-flash-lite --allow-paid-api
```

*(If running from an extracted `code.zip` directory where `main.py` is at the folder root, run `...\python.exe main.py --dataset-dir <path-to-dataset> --output <path-to-output.csv>`.)*

- **Run the Evaluator to generate `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`:**

```powershell
.venv\Scripts\python.exe code/evaluation/main.py
```

- **Run the Complete Test Suite (49 unit, negative, integration, and regression tests):**

```powershell
.venv\Scripts\python.exe -W error -m unittest discover -s code/tests -v
```

## 3. Architecture & Design Notes

### Deterministic Evidence, Constraints & Comparison Handling
- **Read-Only Data & `as_of` Cutoffs (`db_loader.py`, `time_filter.py`):** Queries all 8 SQLite databases via `?mode=ro` and parses all 30 markdown briefs. Enforces `reported_on <= as_of` (and `effective_on <= as_of` for `ad_limits`), resolving latest snapshots and signed-over-provisional precedence without future leakage.
- **Metric & Cap-Constrained Solver (`metrics.py`, `allocator.py`, `evidence_pack.py`):** Computes `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (including `incentive_cost_usd` and effective-dated per-ad terms), evaluates `<=` / `>=` secondary limits, pools multi-delivery cohorts, enforces `scope.max_spend_usd` / `ad_limit` / indivisible-block constraints, and applies generalized stem/bigram/proper-noun/negation filtering for placement creative requirements.
- **How Comparison Results & Test Feasibility Are Used (`evidence_pack.py`, `request_analyzer.py`, `reasoning_agent.py`):**
  - Completed `ab_tests` (filtered by `reported_on <= as_of`) are aggregated per arm across assigned deliveries, checking primary and secondary limits and flagging confounded multi-element comparisons (`varied` > 1).
  - Proposed A/B tests are structured with isolated `varied` and `held_fixed` dimensions plus `decision_rule`. When request or `ad_limits.reason` texts provide prices, capacities, and dates, `request_analyzer.py` deterministically computes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, delivery/review days, `result_date`, and `fits_deadline`.

### Local Creative-Analysis Backend & Optional Gemini Adapter
- **Deterministic Local Creative Pipeline (`creative_analyzer.py`, `local_vision_helper.ps1`, `cache/creative_catalog.json`):** Analyzes each unique media asset once (SHA-256 cached) at `$0.00` API cost using `.NET System.Drawing` (dimensions, brightness, contrast, edge density, saturation, dominant tone, top-75%/bottom-25% crops), `Windows.Media.Ocr` (`en-GB` full and spatial OCR), and Media Foundation (1.5s MP4 frame decoding + scene-change MAD deltas + keyframe OCR).
- **Provider Abstraction & Optional Gemini Adapter (`llm_provider.py`, `reasoning_agent.py`, `main.py`):** Defaults to `DeterministicFallbackProvider` (`deterministic_local` / `rule_synthesizer_v1`, `$0.00`, 0 API tokens) with Python constraint locks preventing any LLM override of allocations (`allocations_json`, `unallocated_budget_usd`), metrics (`decision_metrics_json`), test feasibility math, `analyzed` comparison findings, `source_id` / `ad_variant_id` citations, or fabricated canonical entity IDs in prose (`_contains_unverified_entity_ids`). `GeminiReasoningProvider` supports optional `google-genai` structured JSON calls (`GEMINI_API_KEY` loaded from environment, `code/.env`, or repo-root `.env`; default model `gemini-2.5-flash-lite` via `--gemini-model`, `temperature=0.0`, stripped markdown JSON fences), receives retrieved evidence via `build_llm_evidence_view` (without pre-baked `default_*` templates), fails fast with `PaidAPIDisabledError` if `--allow-paid-api` is omitted, and falls back safely to deterministic mode on runtime SDK/network/parse errors unless `--no-fallback` is set (recording `requested_provider`, `requested_model`, `fallback_used`, and `fallback_reason` in `agent_traces.jsonl`, and aggregated fallback counts in `usage_report.md`).
- **Mock Tests vs. Live API Execution (`tests/test_phase3.py`):** All Gemini and LLM constraint tests in the 49-test suite run offline against `MockLLMProvider` (`mock_llm`) and mocked `google.genai` modules with zero live network calls, tokens, or spend. No live Gemini API calls have been executed for the generated `output.csv` or `agent_traces.jsonl`.

### Evaluator Review Process (`evaluation/evaluator.py`, `evaluation/usage_reporter.py`)
- Audits every row of `output.csv` and `agent_traces.jsonl` across CSV/JSON schema, 500-case ID coverage (missing/duplicate/extra), budget reconciliation, eligibility/caps/indivisible blocks, primary & secondary metrics (`null` vs `0`), `as_of` cutoff compliance, A/B `arms` & test feasibility math, creative IDs & OCR/timestamp grounding, and objective alignment.
- Separates hard failures (`FAIL`), warnings (`PASS_WITH_WARNINGS`), and informational notes (`PASS`) in `evaluation/evaluation.md`, and logs per-provider/model calls, tokens, and costs in `evaluation/usage_report.md`.

### Reproducibility, Cost & Nondeterminism
- **Default Production Run (`deterministic_local` + `local_vision`):** Used to generate the submitted 500-case `output.csv`, `agent_traces.jsonl`, `evaluation.md`, and `usage_report.md` (`0` paid API calls, `0` LLM tokens, `$0.000000` actual API cost, 100% reproducible across runs).
- **Optional Paid LLM Mode (`google_gemini`):** Available via `--provider gemini --allow-paid-api` (not executed for the submitted `output.csv`); uses live `GeminiReasoningProvider` JSON generation (`temperature=0.0`), which introduces minor LLM phrasing nondeterminism in `rationale` and proposed test text while keeping allocations, metrics, feasibility math, and citations deterministically locked.
- **Offline Mock Verification:** `MockLLMProvider` and mocked SDK tests verify prompt payload construction, tamper guards, fence stripping, `.env` loading, paid-API gating, and runtime fallback without incurring API charges.

## 4. Known Limitations (Zero-Cost Configuration)
1. **No audio extraction or speech transcription** for `.mp4` videos (`AnalyzeVideo` decodes the video stream only).
2. **No open-vocabulary object, person, or logo detection** beyond extracted OCR text, pixel quality/layout metrics, and filename/copy metadata (`26/28` low-resolution `360px`-wide videos returned empty OCR).
3. **No live fast/strong model routing** (`main.py` selects one provider per run; `OpenAIReasoningProvider` and `GeminiVisionBackend` remain gated stubs).
4. **No LLM semantic judge** in the evaluator (free-text `rationale` and `proposed_change` prose nuances are checked deterministically for IDs, numbers, and OCR/timestamp grounding rather than scored by an LLM judge).

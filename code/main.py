"""CLI entry point for generating campaign budget plans and execution traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_analyzer import CreativeAnalyzerPipeline
from db_loader import DatasetStore, load_requests_csv
from evidence_pack import build_case_evidence_pack
from llm_provider import (
    DeterministicFallbackProvider,
    GeminiReasoningProvider,
    LLMReasoningProvider,
    OpenAIReasoningProvider,
    PaidAPIDisabledError,
    load_dotenv_if_present,
)
from reasoning_agent import CampaignReasoningAgent, _default_synthesizer
from schema_validator import DecisionRecord, write_output_csv


def _select_provider(
    name: str,
    allow_paid_api: bool,
    gemini_model: str = "gemini-2.5-flash-lite",
) -> LLMReasoningProvider:
    if name == "deterministic":
        return DeterministicFallbackProvider(synthesizer=_default_synthesizer)
    if name == "gemini":
        if not allow_paid_api:
            raise PaidAPIDisabledError(
                "Gemini provider is disabled; pass --allow-paid-api / allow_paid_api=True."
            )
        return GeminiReasoningProvider(model_name=gemini_model, allow_paid_api=allow_paid_api)
    if name == "openai":
        if not allow_paid_api:
            raise PaidAPIDisabledError(
                "OpenAI provider is disabled; pass --allow-paid-api / allow_paid_api=True."
            )
        return OpenAIReasoningProvider(allow_paid_api=allow_paid_api)
    raise ValueError(f"Unsupported provider: {name}")


def run_pipeline(
    dataset_dir: Path,
    requests_csv: Path,
    output_csv: Path,
    cache_path: Path,
    trace_dir: Optional[Path] = None,
    provider_name: str = "deterministic",
    allow_paid_api: bool = False,
    limit: Optional[int] = None,
    gemini_model: str = "gemini-2.5-flash-lite",
    allow_fallback: bool = True,
) -> list[DecisionRecord]:
    """Execute the full deterministic + creative + reasoning pipeline end-to-end."""
    load_dotenv_if_present(CODE_DIR / ".env")
    load_dotenv_if_present(CODE_DIR.parent / ".env")
    store = DatasetStore(dataset_dir)
    requests = load_requests_csv(requests_csv)
    if limit is not None:
        requests = requests[:limit]

    creative_pipe = CreativeAnalyzerPipeline(dataset_dir, cache_path)
    creative_profiles = creative_pipe.analyze_store(store, persist=True)

    provider = _select_provider(provider_name, allow_paid_api=allow_paid_api, gemini_model=gemini_model)
    agent = CampaignReasoningAgent(provider=provider, allow_fallback=allow_fallback)

    records: list[DecisionRecord] = []
    traces: list[dict] = []

    for req in requests:
        pack = build_case_evidence_pack(req, store, creative_cache=creative_pipe.cache)
        rec, tr = agent.decide_case(pack, creative_profiles)
        records.append(rec)
        traces.append(tr.to_dict())

    write_output_csv(records, output_csv)

    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_file = trace_dir / "agent_traces.jsonl"
        with trace_file.open("w", encoding="utf-8", newline="\n") as tf:
            for item in traces:
                tf.write(json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n")

    return records


def main(argv: Optional[list[str]] = None) -> int:
    repo_root = CODE_DIR.parent
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate Campaign Agent.")
    parser.add_argument("--dataset-dir", type=Path, default=repo_root / "dataset")
    parser.add_argument("--input", type=Path, default=None, help="Override requests CSV path.")
    parser.add_argument("--sample", action="store_true", help="Run against sample_marketing_requests.csv.")
    parser.add_argument("--output", type=Path, default=repo_root / "output.csv")
    parser.add_argument("--cache", type=Path, default=CODE_DIR / "cache" / "creative_catalog.json")
    parser.add_argument("--trace-dir", type=Path, default=CODE_DIR / "evaluation" / "traces")
    parser.add_argument("--provider", choices=("deterministic", "gemini", "openai"), default="deterministic")
    parser.add_argument("--gemini-model", default="gemini-2.5-flash-lite", help="Gemini model ID when --provider gemini.")
    parser.add_argument("--allow-paid-api", action="store_true", help="Explicitly permit paid API calls.")
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of falling back to deterministic mode on LLM call/parse error.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests processed.")
    args = parser.parse_args(argv)

    req_csv = args.input or (
        args.dataset_dir / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    )
    records = run_pipeline(
        dataset_dir=args.dataset_dir,
        requests_csv=req_csv,
        output_csv=args.output,
        cache_path=args.cache,
        trace_dir=args.trace_dir,
        provider_name=args.provider,
        allow_paid_api=args.allow_paid_api,
        limit=args.limit,
        gemini_model=args.gemini_model,
        allow_fallback=not args.no_fallback,
    )
    print(f"Generated {len(records)} validated records -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

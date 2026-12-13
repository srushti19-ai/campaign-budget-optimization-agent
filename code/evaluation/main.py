"""CLI entry point for Phase 4 deterministic evaluation and usage reporting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent

for p in (str(EVAL_DIR), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluator import RunEvaluationSummary, evaluate_run, render_evaluation_markdown
from usage_reporter import render_usage_report_markdown


def run_evaluation(
    dataset_dir: Path,
    requests_csv: Path,
    output_csv: Path,
    traces_jsonl: Optional[Path],
    cache_path: Optional[Path],
    eval_md_out: Path,
    usage_md_out: Path,
    run_label: str = "Evaluation Run",
    test_suite_summary: Optional[str] = None,
    include_500_projection: bool = True,
) -> RunEvaluationSummary:
    """Evaluate output CSV + traces and write evaluation.md and usage_report.md."""
    summary = evaluate_run(
        dataset_dir=dataset_dir,
        requests_csv=requests_csv,
        output_csv=output_csv,
        traces_jsonl=traces_jsonl,
        cache_path=cache_path,
    )
    eval_md = render_evaluation_markdown(
        summary, run_label=run_label, test_suite_summary=test_suite_summary
    )
    eval_md_out.parent.mkdir(parents=True, exist_ok=True)
    eval_md_out.write_text(eval_md, encoding="utf-8", newline="\n")

    usage_md = render_usage_report_markdown(
        traces_jsonl=traces_jsonl,
        cache_path=cache_path,
        run_label=run_label,
        include_500_projection=include_500_projection,
    )
    usage_md_out.parent.mkdir(parents=True, exist_ok=True)
    usage_md_out.write_text(usage_md, encoding="utf-8", newline="\n")

    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate campaign agent outputs and write reports.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--sample", action="store_true", help="Evaluate against sample_marketing_requests.csv & sample_output.csv.")
    parser.add_argument("--requests", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--traces", type=Path, default=EVAL_DIR / "traces" / "agent_traces.jsonl")
    parser.add_argument("--cache", type=Path, default=CODE_DIR / "cache" / "creative_catalog.json")
    parser.add_argument("--eval-md", type=Path, default=EVAL_DIR / "evaluation.md")
    parser.add_argument("--usage-md", type=Path, default=EVAL_DIR / "usage_report.md")
    parser.add_argument("--label", type=str, default=None)
    args = parser.parse_args(argv)

    req_csv = args.requests or (
        args.dataset_dir / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    )
    out_csv = args.output or (
        args.dataset_dir / "sample_output.csv" if args.sample else REPO_ROOT / "output.csv"
    )
    label = args.label or ("Sample Dataset Audit (37 cases)" if args.sample else "Full Scored Run Audit (500 cases)")

    summary = run_evaluation(
        dataset_dir=args.dataset_dir,
        requests_csv=req_csv,
        output_csv=out_csv,
        traces_jsonl=args.traces if args.traces and args.traces.exists() else None,
        cache_path=args.cache,
        eval_md_out=args.eval_md,
        usage_md_out=args.usage_md,
        run_label=label,
        include_500_projection=args.sample,
    )
    print(
        f"Evaluated {summary.total_requests} cases -> "
        f"PASS={summary.pass_count}, WARN={summary.warn_count}, FAIL={summary.fail_count}"
    )
    return 0 if summary.fail_count == 0 and not summary.run_level_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

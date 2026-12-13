"""Token usage, local processing, and cost report generator for usage_report.md."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional


def load_trace_records(traces_jsonl: Optional[Path]) -> list[dict[str, Any]]:
    """Load per-case trace records from JSONL."""
    if traces_jsonl is None or not traces_jsonl.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in traces_jsonl.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def render_usage_report_markdown(
    traces_jsonl: Optional[Path],
    cache_path: Optional[Path] = None,
    run_label: str = "Phase 4 Sample-Set Audit",
    include_500_projection: bool = True,
) -> str:
    """Generate evaluation/usage_report.md clearly separating actuals from estimates."""
    traces = load_trace_records(traces_jsonl)
    n_reqs = len(traces)

    by_model: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "in_tok": 0, "out_tok": 0, "cost_usd": 0.0, "latency_ms": 0.0}
    )
    paid_calls = 0
    fallback_calls = 0
    fallback_reasons: dict[str, int] = defaultdict(int)

    for tr in traces:
        u = tr.get("usage") or {}
        prov = str(u.get("provider") or tr.get("provider") or "unknown")
        mod = str(u.get("model") or tr.get("model") or "unknown")
        in_tok = int(u.get("input_tokens") or 0)
        out_tok = int(u.get("output_tokens") or 0)
        cost = float(u.get("estimated_cost_usd") or 0.0)
        lat = float(u.get("latency_ms") or 0.0)
        if prov not in ("deterministic_local", "mock_llm", "unknown"):
            paid_calls += 1
        if tr.get("fallback_used"):
            fallback_calls += 1
            reason = str(tr.get("fallback_reason") or "Unknown error").split("\n", 1)[0][:120]
            fallback_reasons[reason] += 1

        bucket = by_model[(prov, mod)]
        bucket["calls"] += 1
        bucket["in_tok"] += in_tok
        bucket["out_tok"] += out_tok
        bucket["cost_usd"] += cost
        bucket["latency_ms"] += lat

    total_calls = sum(b["calls"] for b in by_model.values())
    total_in = sum(b["in_tok"] for b in by_model.values())
    total_out = sum(b["out_tok"] for b in by_model.values())
    total_tok = total_in + total_out
    total_cost = sum(b["cost_usd"] for b in by_model.values())

    avg_tok = (total_tok / n_reqs) if n_reqs > 0 else 0.0
    avg_cost = (total_cost / n_reqs) if n_reqs > 0 else 0.0

    # Local creative processing stats
    cache_entries = 0
    local_vision_count = 0
    vision_api_count = 0
    if cache_path is not None and cache_path.exists():
        raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        entries = (raw_cache.get("entries") or {}).values()
        cache_entries = len(list(entries))
        for e in (raw_cache.get("entries") or {}).values():
            if e.get("analysis_source") == "local_vision":
                local_vision_count += 1
            elif e.get("analysis_source") == "vision_api":
                vision_api_count += 1

    lines: list[str] = [
        f"# Token Usage and Cost Report — {run_label}",
        "",
        "## 1. Actual Observed Run Usage",
        "",
        f"- **Trace file:** `{traces_jsonl or 'none'}`",
        f"- **Requests in audited run:** {n_reqs}",
        f"- **Total model calls:** {total_calls}",
        f"- **Paid API calls made:** {paid_calls}",
        f"- **Safe deterministic fallbacks used:** {fallback_calls}",
        f"- **Total input tokens:** {total_in}",
        f"- **Total output tokens:** {total_out}",
        f"- **Total tokens:** {total_tok}",
        f"- **Average tokens per request:** {avg_tok:.2f}",
        f"- **Actual total API cost (USD):** ${total_cost:.6f}",
        f"- **Average cost per request (USD):** ${avg_cost:.6f}",
        "",
        "### Per-Model Breakdown (Actual)",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Actual Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    if by_model:
        for (prov, mod), b in sorted(by_model.items()):
            btok = b["in_tok"] + b["out_tok"]
            bavg = (btok / n_reqs) if n_reqs > 0 else 0.0
            lines.append(
                f"| {prov} | {mod} | {b['calls']} | {b['in_tok']} | {b['out_tok']} | {btok} | {bavg:.2f} | ${b['cost_usd']:.6f} |"
            )
    else:
        lines.append("| none | none | 0 | 0 | 0 | 0 | 0.00 | $0.000000 |")

    lines.extend([
        "",
        "## 2. Actual Local Processing (Non-API)",
        "",
        f"- **Creative cache file:** `{cache_path or 'none'}`",
        f"- **Cached unique media assets:** {cache_entries}",
        f"- **Analyzed via local Windows GDI+ / WinRT OCR / Media Foundation (`local_vision`):** {local_vision_count} assets ($0.00 API cost)",
        f"- **Analyzed via paid Vision API (`vision_api`):** {vision_api_count} assets",
    ])

    if include_500_projection:
        lines.extend([
            "",
            "## 3. Estimates for Full 500-Request Run (Projected, Not Yet Executed)",
            "",
            "> **Note:** The numbers below are *estimates* only. No 500-request production run or paid API calls have been executed in Phase 4.",
            "",
            "| Execution Mode | Est. Calls (500 Reqs) | Est. Tokens | Est. Cost (USD) | Notes |",
            "| --- | ---: | ---: | ---: | --- |",
            "| Deterministic Local (`deterministic_local` + cached `local_vision`) | 500 local decisions | 0 API tokens | $0.000000 | Default offline mode; zero paid API calls |",
            "| Optional `gemini-2.5-flash-lite` reasoning (if approved) | 500 LLM calls | ~900K in / ~150K out (est.) | ~$0.150000 (est.) | Based on ~$0.10/1M in, ~$0.40/1M out; disabled unless `--allow-paid-api` |",
        ])

    return "\n".join(lines) + "\n"

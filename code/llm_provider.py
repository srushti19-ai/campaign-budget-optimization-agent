"""Provider abstraction for LLM reasoning with offline deterministic fallback and paid-API gating."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol


def load_dotenv_if_present(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from a .env file without overwriting existing env vars."""
    if not env_path.exists() or not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ and val != "your_api_key_here":
            os.environ[key] = val


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class PaidAPIDisabledError(PermissionError):
    """Raised when a live LLM API provider is invoked without explicit approval."""


class MissingAPIKeyError(RuntimeError):
    """Raised when a live LLM API provider is enabled but its API key is missing."""


class MissingDependencyError(RuntimeError):
    """Raised when an optional external SDK dependency is not installed."""


GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}


@dataclass(frozen=True)
class LLMUsage:
    """Per-call token and cost telemetry for usage_report.md."""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float


class LLMReasoningProvider(Protocol):
    """Protocol implemented by deterministic, mock, and live LLM reasoning providers."""

    provider_name: str
    model_name: str

    def generate_structured(
        self,
        payload: dict[str, Any],
        system_prompt: str = "",
    ) -> tuple[dict[str, Any], LLMUsage]:
        """Generate structured reasoning fields from a pre-verified CaseEvidencePack payload."""
        ...


class DeterministicFallbackProvider:
    """Zero-cost offline reasoning provider requiring no API keys or network calls."""

    provider_name = "deterministic_local"
    model_name = "rule_synthesizer_v1"

    def __init__(
        self,
        synthesizer: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
    ) -> None:
        self._synthesizer = synthesizer

    def generate_structured(
        self,
        payload: dict[str, Any],
        system_prompt: str = "",
    ) -> tuple[dict[str, Any], LLMUsage]:
        t0 = time.perf_counter()
        if self._synthesizer is not None:
            out = self._synthesizer(payload)
        else:
            out = {
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [],
                "rationale": payload.get("default_rationale", "Decision derived from verified evidence."),
            }
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=dt_ms,
        )
        return out, usage


class MockLLMProvider:
    """Deterministic mock provider for unit and adversarial constraint-guard tests."""

    provider_name = "mock_llm"

    def __init__(
        self,
        response_fn: Callable[[dict[str, Any]], dict[str, Any]],
        model_name: str = "mock-reasoning-v1",
        input_tokens: int = 120,
        output_tokens: int = 60,
    ) -> None:
        self.model_name = model_name
        self._response_fn = response_fn
        self._in_tok = input_tokens
        self._out_tok = output_tokens

    def generate_structured(
        self,
        payload: dict[str, Any],
        system_prompt: str = "",
    ) -> tuple[dict[str, Any], LLMUsage]:
        t0 = time.perf_counter()
        out = self._response_fn(payload)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=self._in_tok,
            output_tokens=self._out_tok,
            estimated_cost_usd=0.0,
            latency_ms=dt_ms,
        )
        return out, usage


class GeminiReasoningProvider:
    """Gated Gemini API provider adapter (never calls network unless allow_paid_api=True)."""

    provider_name = "google_gemini"

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash-lite",
        allow_paid_api: bool = False,
        api_key_env: str = "GEMINI_API_KEY",
    ) -> None:
        self.model_name = model_name
        self.allow_paid_api = allow_paid_api
        self.api_key_env = api_key_env

    def generate_structured(
        self,
        payload: dict[str, Any],
        system_prompt: str = "",
    ) -> tuple[dict[str, Any], LLMUsage]:
        if not self.allow_paid_api:
            raise PaidAPIDisabledError(
                "Paid LLM API calls are disabled. Pass allow_paid_api=True only after approval."
            )
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise MissingAPIKeyError(f"Environment variable {self.api_key_env} is not set.")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise MissingDependencyError(
                "Optional dependency 'google-genai' is not installed. "
                "Install with: .venv\\Scripts\\python.exe -m pip install google-genai"
            ) from exc

        t0 = time.perf_counter()
        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt or None,
            response_mime_type="application/json",
            temperature=0.0,
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
            config=config,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        raw_text = _strip_json_fences(getattr(response, "text", None) or "{}")
        if not raw_text:
            raw_text = "{}"
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Gemini response must decode to a JSON object.")

        um = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        in_rate, out_rate = GEMINI_PRICING_PER_1M.get(self.model_name, (0.10, 0.40))
        est_cost = round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 6)

        usage = LLMUsage(
            provider=self.provider_name,
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=est_cost,
            latency_ms=dt_ms,
        )
        return parsed, usage


class OpenAIReasoningProvider:
    """Gated OpenAI API provider adapter (never calls network unless allow_paid_api=True)."""

    provider_name = "openai"

    def __init__(
        self,
        model_name: str = "gpt-4.1-mini",
        allow_paid_api: bool = False,
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        self.model_name = model_name
        self.allow_paid_api = allow_paid_api
        self.api_key_env = api_key_env

    def generate_structured(
        self,
        payload: dict[str, Any],
        system_prompt: str = "",
    ) -> tuple[dict[str, Any], LLMUsage]:
        if not self.allow_paid_api:
            raise PaidAPIDisabledError(
                "Paid LLM API calls are disabled. Pass allow_paid_api=True only after approval."
            )
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise MissingAPIKeyError(f"Environment variable {self.api_key_env} is not set.")
        raise NotImplementedError("Live OpenAI call adapter awaits explicit approval and SDK setup.")

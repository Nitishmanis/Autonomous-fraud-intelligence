"""Configurable LLM Gateway with retries, backoff, budgets, and deterministic mock mode."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when LLM call, token, or API cost budget is exhausted."""


@dataclass
class LLMGatewayConfig:
    """Configuration for multi-provider LLM routing and resource budgets."""

    provider: str = "mock"  # "mock", "gemini", "groq", "openai", "ollama"
    model: str = "gemini/gemini-2.0-flash"
    fallback_provider: str = "mock"
    temperature: float = 0.1
    timeout_seconds: int = 30
    max_retries: int = 2
    base_retry_delay_seconds: float = 1.0
    max_llm_calls: int = 30
    max_total_tokens: int = 120_000
    max_api_cost_usd: float = 2.00


@dataclass
class LLMUsageTracker:
    """Accumulated LLM usage metrics across an investigation."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    providers_used: list[str] = field(default_factory=list)


class LLMGateway:
    """Provider-abstracted LLM gateway supporting Gemini, Groq, OpenAI, Ollama & Mock."""

    def __init__(self, config: LLMGatewayConfig | None = None) -> None:
        self.config = config or self._from_env()
        self.usage = LLMUsageTracker()

    @classmethod
    def _from_env(cls) -> LLMGatewayConfig:
        provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
        default_models = {
            "gemini": "gemini/gemini-2.0-flash",
            "groq": "groq/llama-3.3-70b-versatile",
            "openai": "gpt-4o-mini",
            "ollama": "ollama/llama3.1",
            "mock": "mock/deterministic-banking-agent",
        }
        model = os.getenv("LLM_MODEL", default_models.get(provider, "mock/deterministic"))
        return LLMGatewayConfig(provider=provider, model=model)

    def _has_credentials_for(self, provider: str) -> bool:
        if provider == "mock":
            return True
        if provider == "gemini":
            return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        if provider == "groq":
            return bool(os.getenv("GROQ_API_KEY"))
        if provider == "openai":
            return bool(os.getenv("OPENAI_API_KEY"))
        if provider == "ollama":
            return bool(os.getenv("OLLAMA_BASE_URL", "").strip())
        return False

    def _effective_provider(self) -> str:
        prov = self.config.provider.lower()
        if self._has_credentials_for(prov):
            return prov
        logger.info(
            "No credentials configured for provider '%s'; falling back to '%s'.",
            prov,
            self.config.fallback_provider,
        )
        return self.config.fallback_provider.lower()

    def _check_budget(self) -> None:
        if self.usage.calls >= self.config.max_llm_calls:
            raise BudgetExceededError("Maximum LLM call budget exhausted.")
        total_tok = self.usage.prompt_tokens + self.usage.completion_tokens
        if total_tok >= self.config.max_total_tokens:
            raise BudgetExceededError("Maximum LLM token budget exhausted.")
        if self.usage.estimated_cost_usd >= self.config.max_api_cost_usd:
            raise BudgetExceededError("Maximum LLM API cost budget exhausted.")

    def _resolve_model_name(self, provider: str) -> str:
        model = self.config.model
        if provider == "gemini" and not model.startswith("gemini/"):
            return f"gemini/{model}"
        if provider == "groq" and not model.startswith("groq/"):
            return f"groq/{model}"
        if provider == "ollama" and not model.startswith("ollama/"):
            return f"ollama/{model}"
        return model

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
        mock_builder: Callable[[], T],
    ) -> tuple[T, dict[str, Any]]:
        """Invoke configured LLM (with retries & fallback) or deterministic mock builder."""
        self._check_budget()
        eff_provider = self._effective_provider()

        if eff_provider == "mock":
            result = mock_builder()
            p_tok = max(50, len(system_prompt.split()) + len(user_prompt.split()))
            c_tok = max(40, len(result.model_dump_json().split()))
            self.usage.calls += 1
            self.usage.prompt_tokens += p_tok
            self.usage.completion_tokens += c_tok
            self.usage.providers_used.append("mock")
            return result, {
                "provider": "mock",
                "mode": "deterministic_offline",
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": 0.0,
            }

        import litellm

        model_name = self._resolve_model_name(eff_provider)
        schema_hint = json.dumps(schema_cls.model_json_schema(), indent=2)
        messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "Respond ONLY with valid JSON conforming strictly to this schema:\n"
                    f"{schema_hint}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "timeout": self.config.timeout_seconds,
                    "response_format": {"type": "json_object"},
                }
                if eff_provider == "ollama":
                    kwargs["api_base"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
                elif eff_provider == "openai" and os.getenv("OPENAI_API_BASE"):
                    kwargs["api_base"] = os.getenv("OPENAI_API_BASE")

                resp = litellm.completion(**kwargs)
                raw_text = resp.choices[0].message.content
                parsed = schema_cls.model_validate_json(raw_text)

                usage_obj = getattr(resp, "usage", None)
                p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
                cost = float(litellm.completion_cost(completion_response=resp) or 0.0)

                self.usage.calls += 1
                self.usage.prompt_tokens += p_tok
                self.usage.completion_tokens += c_tok
                self.usage.estimated_cost_usd += cost
                self.usage.providers_used.append(eff_provider)
                return parsed, {
                    "provider": eff_provider,
                    "mode": "live_llm",
                    "model": model_name,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cost_usd": round(cost, 6),
                }
            except Exception as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    delay = self.config.base_retry_delay_seconds * (2**attempt)
                    logger.warning(
                        "LLM call failed (%s), retrying in %.1fs...", exc, delay
                    )
                    time.sleep(delay)

        logger.warning(
            "Live LLM provider '%s' failed after retries (%s); falling back to '%s'.",
            eff_provider,
            last_err,
            self.config.fallback_provider,
        )
        if self.config.fallback_provider == "mock":
            result = mock_builder()
            self.usage.calls += 1
            self.usage.providers_used.append("mock_fallback")
            return result, {
                "provider": "mock_fallback",
                "mode": "fallback_after_error",
                "error": str(last_err),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
            }
        raise RuntimeError(f"LLM gateway failed: {last_err}")

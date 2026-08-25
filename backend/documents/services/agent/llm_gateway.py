"""Central LLM gateway for reasoning and answer synthesis.

Financial values never come from this module. They are produced by deterministic
tools/retrieval and normalized by the Evidence Builder before an LLM sees them.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import requests
from openai import OpenAI

from documents.services.ollama_config import get_ollama_base_url


@dataclass(frozen=True)
class LLMCall:
    content: str
    provider: str
    model: str
    purpose: str
    elapsed_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    fallback_from: str | None = None

    def trace(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("content")
        return data


class LLMProviderError(RuntimeError):
    """Raised when both the selected provider and its fallback fail."""


def _truthy(name: str, default: str = "false") -> bool:
    return os.environ.get(name, default).strip().lower() in {
        "1", "true", "yes", "on",
    }


def get_reasoning_provider() -> str:
    provider = os.environ.get("REASONING_LLM_PROVIDER", "openai").strip().lower()
    if provider not in {"openai", "ollama"}:
        raise ValueError("REASONING_LLM_PROVIDER doit être 'openai' ou 'ollama'")
    return provider


def _budget(purpose: str, requested: int) -> int:
    variable = {
        "planner": "OPENAI_PLANNER_MAX_TOKENS",
        "synthesis": "OPENAI_SYNTHESIS_MAX_TOKENS",
        "commentary": "OPENAI_COMMENTARY_MAX_TOKENS",
        "executive_summary": "OPENAI_EXECUTIVE_SUMMARY_MAX_TOKENS",
        "claim_verification": "OPENAI_CLAIM_VERIFICATION_MAX_TOKENS",
        "narrative_consistency": "OPENAI_NARRATIVE_CONSISTENCY_MAX_TOKENS",
        "outlook_verification": "OPENAI_OUTLOOK_VERIFICATION_MAX_TOKENS",
        "financial_report": "OPENAI_FINANCIAL_REPORT_MAX_TOKENS",
        "agent": "OPENAI_AGENT_MAX_TOKENS",
    }.get(purpose, "OPENAI_MAX_OUTPUT_TOKENS")
    value = os.environ.get(variable) or os.environ.get("OPENAI_MAX_OUTPUT_TOKENS")
    if not value:
        return requested
    try:
        return max(64, int(value))
    except ValueError:
        return requested


def _openai_timeout(purpose: str) -> float:
    variable = f"OPENAI_{purpose.upper()}_TIMEOUT_SECONDS"
    return float(os.environ.get(variable) or os.environ.get("OPENAI_TIMEOUT_SECONDS", "45"))


def _openai_chat(messages, *, purpose, max_tokens, temperature, json_mode) -> LLMCall:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
    if not api_key or not base_url:
        raise LLMProviderError("OPENAI_API_KEY et OPENAI_BASE_URL sont requis")

    started = time.perf_counter()
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=_openai_timeout(purpose),
        max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "1")),
    )
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": _budget(purpose, max_tokens),
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    usage = response.usage
    return LLMCall(
        content=response.choices[0].message.content or "",
        provider="openai",
        model=response.model or model,
        purpose=purpose,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
    )


def _ollama_chat(messages, *, purpose, max_tokens, temperature, json_mode) -> LLMCall:
    model = os.environ.get("OLLAMA_REASONING_MODEL", "qwen3.5:9b").strip()
    started = time.perf_counter()
    payload = {
        "model": model,
        "messages": messages,
        "think": False,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": int(os.environ.get("OLLAMA_REASONING_CONTEXT", "16384")),
        },
    }
    if json_mode:
        payload["format"] = "json"
    response = requests.post(
        f"{get_ollama_base_url()}/api/chat",
        json=payload,
        timeout=float(os.environ.get("OLLAMA_CHAT_TIMEOUT_SECONDS", "60")),
    )
    response.raise_for_status()
    data = response.json()
    input_tokens = data.get("prompt_eval_count")
    output_tokens = data.get("eval_count")
    total_tokens = (
        input_tokens + output_tokens
        if isinstance(input_tokens, int) and isinstance(output_tokens, int)
        else None
    )
    return LLMCall(
        content=data["message"]["content"],
        provider="ollama",
        model=model,
        purpose=purpose,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def chat(
    messages: list[dict[str, str]],
    *,
    purpose: str,
    max_tokens: int,
    temperature: float = 0,
    json_mode: bool = False,
    provider: str | None = None,
) -> LLMCall:
    """Call the selected reasoning provider and optionally fall back to Ollama."""
    role_provider = os.environ.get(f"{purpose.upper()}_LLM_PROVIDER")
    selected = (provider or role_provider or get_reasoning_provider()).strip().lower()
    callers = {"openai": _openai_chat, "ollama": _ollama_chat}
    if selected not in callers:
        raise ValueError(f"Fournisseur LLM inconnu : {selected}")
    started = time.perf_counter()
    try:
        return callers[selected](
            messages,
            purpose=purpose,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode,
        )
    except Exception as primary_error:
        fallback_default = os.environ.get("OPENAI_FALLBACK_TO_OLLAMA", "true")
        fallback_enabled = _truthy(
            f"OPENAI_{purpose.upper()}_FALLBACK_TO_OLLAMA",
            fallback_default,
        )
        if selected != "openai" or not fallback_enabled:
            raise LLMProviderError(
                f"Échec du fournisseur {selected}: {type(primary_error).__name__}"
            ) from primary_error
        try:
            fallback = _ollama_chat(
                messages,
                purpose=purpose,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
            )
            return replace(
                fallback,
                elapsed_seconds=round(time.perf_counter() - started, 3),
                fallback_from="openai",
            )
        except Exception as fallback_error:
            raise LLMProviderError(
                "Échec de GPT-4o-mini et du fallback Ollama"
            ) from fallback_error


def build_agent_model(*, max_tokens: int, provider: str | None = None):
    """Build a tool-calling LangChain model for the ReAct agents."""
    selected = (provider or os.environ.get("AGENT_LLM_PROVIDER") or get_reasoning_provider()).lower()
    if selected == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            temperature=0,
            max_tokens=_budget("agent", max_tokens),
            timeout=float(os.environ.get("OPENAI_TIMEOUT_SECONDS", "45")),
            max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", "1")),
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.environ.get("OLLAMA_REASONING_MODEL", "qwen3.5:9b"),
            temperature=0,
            reasoning=False,
            num_predict=max_tokens,
            num_ctx=16384,
            keep_alive="30m",
            base_url=get_ollama_base_url(),
            client_kwargs={"timeout": 45.0},
        )
    raise ValueError(f"AGENT_LLM_PROVIDER inconnu : {selected}")

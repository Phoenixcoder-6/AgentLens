"""
config/llm_provider.py — Pluggable Multi-Provider LLM Factory (Tier 3)
=======================================================================
Eliminates hardcoding to `langchain_groq.ChatGroq` / `GROQ_API_KEY` across
EvidenceExtractor, LLMExplainer, Dashboard AI summaries, and `/health`.

Supported providers (via `AGENTLENS_LLM_PROVIDER` or `config.yaml` `llm.provider`):
  - `groq`       — Groq Cloud (uses `ChatGroq` if installed, else OpenAI-compatible HTTPS)
  - `openai`     — OpenAI or any OpenAI-compatible endpoint (Azure, vLLM, Together, OpenRouter)
                   via `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` / `llm.base_url`
  - `anthropic`  — Anthropic Claude Messages API via `ANTHROPIC_API_KEY`
  - `ollama`     — Local Ollama server via `OLLAMA_BASE_URL` (default `http://localhost:11434`)
  - `auto`       — Auto-detects provider from configured API keys / model prefix

Every returned client implements the LangChain-compatible `.invoke(messages)` and
`.with_structured_output(pydantic_schema)` interface, backed by zero-dependency
`httpx` HTTP clients when provider-specific LangChain packages are not installed.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, SecretStr

from config.config_loader import get

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("groq", "openai", "anthropic", "ollama", "auto")

DEFAULT_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "ollama": "http://localhost:11434",
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


@dataclass
class LLMResponse:
    """Lightweight LangChain-AIMessage-compatible response container."""

    content: str
    response_metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_messages(messages: list[Any]) -> list[dict[str, str]]:
    """Convert LangChain message objects or dicts into standard {role, content} dicts."""
    normalized: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role", "user")).lower()
            content = str(msg.get("content", ""))
        else:
            msg_type = str(getattr(msg, "type", "")).lower()
            cls_name = type(msg).__name__.lower()
            if msg_type == "system" or "system" in cls_name:
                role = "system"
            elif msg_type in ("ai", "assistant") or "ai" in cls_name:
                role = "assistant"
            else:
                role = "user"
            content = str(getattr(msg, "content", msg))
        normalized.append({"role": role, "content": content})
    return normalized


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM text response."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from structured LLM output")
    return parsed


class _StructuredOutputWrapper:
    """Wraps a BaseHTTPChatClient to return validated Pydantic models."""

    def __init__(self, client: _BaseHTTPChatClient, schema: type[BaseModel]) -> None:
        self._client = client
        self._schema = schema

    def invoke(self, messages: list[Any]) -> BaseModel:
        schema_json = json.dumps(self._schema.model_json_schema(), indent=2)
        augmented = list(_normalize_messages(messages))
        instruction = (
            "Respond ONLY with a single valid JSON object conforming strictly to this JSON Schema "
            "(no markdown fences, no commentary):\n"
            f"{schema_json}"
        )
        if augmented and augmented[0]["role"] == "system":
            augmented[0] = {
                "role": "system",
                "content": augmented[0]["content"] + "\n\n" + instruction,
            }
        else:
            augmented.insert(0, {"role": "system", "content": instruction})

        resp = self._client.invoke(augmented)
        parsed = _extract_json_object(resp.content)
        return self._schema.model_validate(parsed)


class _BaseHTTPChatClient:
    """Base HTTP chat client implementing `.invoke()` and `.with_structured_output()`."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        http_client: Any | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URLS.get(provider, "")).rstrip("/")
        self.timeout = timeout
        self._http_client = http_client

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        if self._http_client is not None:
            resp = self._http_client.post(url, json=payload, headers=headers, timeout=self.timeout)
        else:
            resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        return dict(resp.json())

    def invoke(self, messages: list[Any]) -> LLMResponse:  # pragma: no cover - overridden
        raise NotImplementedError

    def with_structured_output(self, schema: type[BaseModel]) -> _StructuredOutputWrapper:
        return _StructuredOutputWrapper(self, schema)


class OpenAICompatibleChatClient(_BaseHTTPChatClient):
    """Chat client for OpenAI, Groq, Azure OpenAI, vLLM, OpenRouter, Together, etc."""

    def invoke(self, messages: list[Any]) -> LLMResponse:
        norm = _normalize_messages(messages)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": norm,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        data = self._post_json(f"{self.base_url}/chat/completions", payload, headers)
        choices = data.get("choices") or []
        content = ""
        if choices:
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
        usage = data.get("usage") or {}
        total_tokens = int(
            usage.get("total_tokens")
            or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
        )
        return LLMResponse(
            content=content,
            response_metadata={
                "provider": self.provider,
                "model_name": data.get("model", self.model),
                "token_usage": {
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": total_tokens,
                },
            },
        )


class AnthropicChatClient(_BaseHTTPChatClient):
    """Chat client for the Anthropic Messages API (`/v1/messages`)."""

    def invoke(self, messages: list[Any]) -> LLMResponse:
        norm = _normalize_messages(messages)
        system_parts = [m["content"] for m in norm if m["role"] == "system"]
        chat_msgs = [m for m in norm if m["role"] != "system"]
        if not chat_msgs:
            chat_msgs = [{"role": "user", "content": ""}]

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": chat_msgs,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        data = self._post_json(f"{self.base_url}/messages", payload, headers)
        blocks = data.get("content") or []
        text_chunks = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        content = "".join(text_chunks)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        return LLMResponse(
            content=content,
            response_metadata={
                "provider": "anthropic",
                "model_name": data.get("model", self.model),
                "token_usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            },
        )


class OllamaChatClient(_BaseHTTPChatClient):
    """Chat client for local Ollama servers (`/api/chat`)."""

    def invoke(self, messages: list[Any]) -> LLMResponse:
        norm = _normalize_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": norm,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        data = self._post_json(
            f"{self.base_url}/api/chat",
            payload,
            {"Content-Type": "application/json"},
        )
        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)
        return LLMResponse(
            content=content,
            response_metadata={
                "provider": "ollama",
                "model_name": data.get("model", self.model),
                "token_usage": {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            },
        )


def resolve_llm_provider(
    provider: str | None = None,
    model_name: str | None = None,
) -> str:
    """
    Resolve active LLM provider from explicit argument, `AGENTLENS_LLM_PROVIDER`,
    `config.yaml` (`llm.provider`), or auto-detection from model prefix / env keys.
    """
    raw = (
        provider
        or os.getenv("AGENTLENS_LLM_PROVIDER")
        or str(get("llm", "provider", "groq") or "groq")
    )
    resolved = raw.strip().lower()
    if resolved == "local":
        return "ollama"

    if resolved == "auto":
        m = (model_name or str(get("llm", "model", "") or "")).lower()
        if m.startswith("claude"):
            return "anthropic"
        if m.startswith("ollama/"):
            return "ollama"
        if os.getenv("GROQ_API_KEY"):
            return "groq"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("ANTHROPIC_API_KEY"):
            return "anthropic"
        if os.getenv("OLLAMA_BASE_URL"):
            return "ollama"
        return "groq"

    if resolved not in ("groq", "openai", "anthropic", "ollama"):
        # Treat custom OpenAI-compatible provider names (vllm, azure, openrouter, together) as openai
        return "openai"
    return resolved


def resolve_provider_api_key(provider: str, explicit_key: str | None = None) -> str | None:
    """Resolve API key for the requested LLM provider."""
    if explicit_key:
        return explicit_key
    env_override = os.getenv("AGENTLENS_LLM_API_KEY")
    if env_override:
        return env_override
    env_var = PROVIDER_ENV_KEYS.get(provider)
    if env_var:
        return os.getenv(env_var)
    return None


def resolve_provider_base_url(provider: str, explicit_base_url: str | None = None) -> str:
    """Resolve base URL for the requested LLM provider."""
    if explicit_base_url:
        return explicit_base_url
    env_override = os.getenv("AGENTLENS_LLM_BASE_URL")
    if env_override:
        return env_override
    if provider == "openai" and os.getenv("OPENAI_BASE_URL"):
        return str(os.getenv("OPENAI_BASE_URL"))
    if provider == "ollama" and os.getenv("OLLAMA_BASE_URL"):
        return str(os.getenv("OLLAMA_BASE_URL"))
    if provider == "anthropic" and os.getenv("ANTHROPIC_BASE_URL"):
        return str(os.getenv("ANTHROPIC_BASE_URL"))
    cfg_url = get("llm", "base_url")
    if cfg_url:
        return str(cfg_url)
    return DEFAULT_BASE_URLS.get(provider, DEFAULT_BASE_URLS["openai"])


def build_chat_model(
    model_name: str | None = None,
    *,
    provider: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    api_key: str | None = None,
    base_url: str | None = None,
    require_api_key: bool = False,
    http_client: Any | None = None,
) -> Any:
    """
    Build a chat model client for Groq, OpenAI/OpenAI-compatible, Anthropic, or Ollama.
    Uses LangChain `ChatGroq` for `groq` when available (preserving full backward compatibility)
    and zero-dependency HTTP chat clients for all other providers or when LangChain extras are absent.
    """
    effective_model = model_name or str(get("llm", "model", "openai/gpt-oss-120b"))
    effective_provider = resolve_llm_provider(provider=provider, model_name=effective_model)
    effective_key = resolve_provider_api_key(effective_provider, explicit_key=api_key)
    effective_url = resolve_provider_base_url(effective_provider, explicit_base_url=base_url)

    if effective_provider != "ollama" and require_api_key and not effective_key:
        env_var = PROVIDER_ENV_KEYS.get(effective_provider, "AGENTLENS_LLM_API_KEY")
        raise OSError(
            f"{env_var} not found for LLM provider '{effective_provider}'. "
            "Set it in your environment or .env file."
        )

    if effective_provider == "groq" and http_client is None:
        try:
            from langchain_groq import ChatGroq

            kwargs: dict[str, Any] = {
                "model": effective_model,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if effective_key:
                kwargs["api_key"] = SecretStr(effective_key)
            return ChatGroq(**kwargs)
        except ImportError:
            pass

    if effective_provider == "anthropic":
        return AnthropicChatClient(
            provider="anthropic",
            model=effective_model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=effective_key,
            base_url=effective_url,
            http_client=http_client,
        )

    if effective_provider == "ollama":
        clean_model = effective_model.removeprefix("ollama/")
        return OllamaChatClient(
            provider="ollama",
            model=clean_model,
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=effective_url,
            http_client=http_client,
        )

    return OpenAICompatibleChatClient(
        provider=effective_provider,
        model=effective_model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=effective_key,
        base_url=effective_url,
        http_client=http_client,
    )


def check_llm_provider_health() -> dict[str, Any]:
    """
    Lightweight readiness check for the configured LLM provider (used by `/health` & `agentlens doctor`).
    Never burns LLM tokens.
    """
    if os.getenv("AGENTLENS_FORCE_LLM_UNREACHABLE") == "1":
        return {
            "status": "unreachable",
            "provider": resolve_llm_provider(),
            "model": str(get("llm", "model") or ""),
            "reason": "AGENTLENS_FORCE_LLM_UNREACHABLE=1",
        }

    model_name = get("llm", "model")
    provider = resolve_llm_provider(model_name=str(model_name or ""))
    if not model_name:
        return {
            "status": "unreachable",
            "provider": provider,
            "model": "",
            "reason": "llm.model is not configured",
        }

    if provider == "groq":
        try:
            import langchain_groq  # noqa: F401

            return {"status": "reachable", "provider": provider, "model": str(model_name)}
        except ImportError:
            # HTTP fallback works whenever API key is configured
            if resolve_provider_api_key("groq"):
                return {"status": "reachable", "provider": provider, "model": str(model_name)}
            return {
                "status": "unreachable",
                "provider": provider,
                "model": str(model_name),
                "reason": "langchain_groq not installed and GROQ_API_KEY not set",
            }

    if provider in ("openai", "anthropic", "ollama"):
        return {
            "status": "reachable",
            "provider": provider,
            "model": str(model_name),
            "base_url": resolve_provider_base_url(provider),
        }

    return {
        "status": "unreachable",
        "provider": provider,
        "model": str(model_name),
        "reason": f"Unknown provider '{provider}'",
    }

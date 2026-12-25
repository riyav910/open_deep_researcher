"""Centralized configuration and LLM provider factory.

Supports Google Gemini (default), OpenAI, and Anthropic via environment
variables, with lazy client initialization, retry/timeout policies, and
lightweight token usage tracking.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from langchain.chat_models import init_chat_model

logger = logging.getLogger(__name__)

PROVIDER_API_KEY_ENV: dict[str, str] = {
    "google_genai": "GOOGLE_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

DEFAULT_MODELS: dict[str, str] = {
    "google_genai": "gemini-3.1-flash-lite",
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-20250514",
}


class ConfigurationError(ValueError):
    """Raised when required configuration or API credentials are invalid."""


def _parse_int_env(name: str, default: int, *, minimum: int = 0) -> int:
    """Parse an integer environment variable with a minimum bound."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _parse_float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    """Parse a float environment variable with a minimum bound."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}, got {value}.")
    return value


@dataclass(frozen=True)
class ResearchConfig:
    """Runtime configuration for the multi-agent deep research workflow."""

    llm_provider: str = "google_genai"
    default_model: str = "gemini-3.1-flash-lite"
    research_model: str = "gemini-3.1-flash-lite"
    supervisor_model: str = "gemini-3.1-flash-lite"
    writer_model: str = "gemini-3.1-flash-lite"
    summarization_model: str = "gemini-3.1-flash-lite"
    compress_model: str = "gemini-3.1-flash-lite"
    temperature: float = 0.0
    max_tokens: int = 32000
    max_retries: int = 3
    timeout_seconds: float = 60.0
    max_researcher_iterations: int = 6
    max_concurrent_researchers: int = 3
    search_max_results: int = 3
    search_max_retries: int = 2
    search_retry_backoff_seconds: float = 1.0

    @classmethod
    def from_env(cls) -> ResearchConfig:
        """Load and validate configuration from environment variables."""
        provider = os.getenv("LLM_PROVIDER", "google_genai").strip().lower()
        if provider not in PROVIDER_API_KEY_ENV:
            supported = ", ".join(sorted(PROVIDER_API_KEY_ENV))
            raise ConfigurationError(
                f"Unsupported LLM_PROVIDER {provider!r}. Supported providers: {supported}."
            )

        default_model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]
        return cls(
            llm_provider=provider,
            default_model=default_model,
            research_model=os.getenv("RESEARCH_MODEL", "").strip() or default_model,
            supervisor_model=os.getenv("SUPERVISOR_MODEL", "").strip() or default_model,
            writer_model=os.getenv("WRITER_MODEL", "").strip() or default_model,
            summarization_model=os.getenv("SUMMARIZATION_MODEL", "").strip() or default_model,
            compress_model=os.getenv("COMPRESS_MODEL", "").strip() or default_model,
            temperature=_parse_float_env("LLM_TEMPERATURE", 0.0, minimum=0.0),
            max_tokens=_parse_int_env("LLM_MAX_TOKENS", 32000, minimum=1),
            max_retries=_parse_int_env("LLM_MAX_RETRIES", 3, minimum=0),
            timeout_seconds=_parse_float_env("LLM_TIMEOUT_SECONDS", 60.0, minimum=0.1),
            max_researcher_iterations=_parse_int_env(
                "MAX_RESEARCHER_ITERATIONS", 6, minimum=1
            ),
            max_concurrent_researchers=_parse_int_env(
                "MAX_CONCURRENT_RESEARCHERS", 3, minimum=1
            ),
            search_max_results=_parse_int_env("SEARCH_MAX_RESULTS", 3, minimum=1),
            search_max_retries=_parse_int_env("SEARCH_MAX_RETRIES", 2, minimum=0),
            search_retry_backoff_seconds=_parse_float_env(
                "SEARCH_RETRY_BACKOFF_SECONDS", 1.0, minimum=0.0
            ),
        )


def resolve_model_spec(model_spec: str, default_provider: str) -> tuple[str, str]:
    """Split a model spec such as 'openai:gpt-4.1' into (provider, model_name)."""
    cleaned = model_spec.strip()
    if ":" in cleaned:
        provider, model_name = cleaned.split(":", 1)
        provider = provider.strip().lower()
        model_name = model_name.strip()
        if not model_name:
            raise ConfigurationError(f"Model specification {model_spec!r} is missing a model name.")
        if provider not in PROVIDER_API_KEY_ENV:
            supported = ", ".join(sorted(PROVIDER_API_KEY_ENV))
            raise ConfigurationError(
                f"Unsupported model provider {provider!r} in {model_spec!r}. "
                f"Supported providers: {supported}."
            )
        return provider, model_name

    if not cleaned:
        raise ConfigurationError("Model name cannot be empty.")
    provider = default_provider.strip().lower()
    if provider not in PROVIDER_API_KEY_ENV:
        supported = ", ".join(sorted(PROVIDER_API_KEY_ENV))
        raise ConfigurationError(
            f"Unsupported model provider {provider!r}. Supported providers: {supported}."
        )
    return provider, cleaned


def validate_api_key(provider: str) -> str:
    """Ensure the required API key environment variable is set for a provider."""
    env_var = PROVIDER_API_KEY_ENV.get(provider)
    if env_var is None:
        supported = ", ".join(sorted(PROVIDER_API_KEY_ENV))
        raise ConfigurationError(
            f"Unsupported model provider {provider!r}. Supported providers: {supported}."
        )
    api_key = os.getenv(env_var, "").strip()
    if not api_key:
        raise ConfigurationError(
            f"Missing API key: set {env_var} in your environment or .env file "
            f"to use provider {provider!r}."
        )
    return api_key


def get_chat_model(
    model_spec: str | None = None,
    *,
    provider: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_retries: int | None = None,
    timeout: float | None = None,
    validate_key: bool = True,
) -> Any:
    """Create a configured LangChain chat model using environment defaults.

    Args:
        model_spec: Optional model name or 'provider:model' string.
        provider: Optional provider override ('google_genai', 'openai', 'anthropic').
        temperature: Optional sampling temperature override.
        max_tokens: Optional max output tokens override.
        max_retries: Optional retry count override.
        timeout: Optional request timeout override in seconds.
        validate_key: Whether to verify the provider API key exists first.

    Returns:
        Initialized LangChain chat model instance.
    """
    cfg = ResearchConfig.from_env()
    resolved_provider, resolved_model = resolve_model_spec(
        model_spec or cfg.default_model,
        provider or cfg.llm_provider,
    )
    if validate_key:
        validate_api_key(resolved_provider)

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "model_provider": resolved_provider,
        "temperature": cfg.temperature if temperature is None else temperature,
        "max_retries": cfg.max_retries if max_retries is None else max_retries,
        "timeout": cfg.timeout_seconds if timeout is None else timeout,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    logger.debug(
        "Initializing chat model provider=%s model=%s temperature=%s max_retries=%s timeout=%s",
        resolved_provider,
        resolved_model,
        kwargs["temperature"],
        kwargs["max_retries"],
        kwargs["timeout"],
    )
    return init_chat_model(**kwargs)


@dataclass
class TokenUsageTracker:
    """Accumulates token usage metadata across LLM invocations."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    by_node: dict[str, int] = field(default_factory=dict)

    def record(self, message: Any, node: str = "unknown") -> None:
        """Record usage_metadata from a LangChain message if present."""
        usage = getattr(message, "usage_metadata", None)
        if not isinstance(usage, dict):
            return
        inp = int(usage.get("input_tokens", 0) or 0)
        out = int(usage.get("output_tokens", 0) or 0)
        tot = int(usage.get("total_tokens", inp + out) or (inp + out))
        self.input_tokens += inp
        self.output_tokens += out
        self.total_tokens += tot
        self.calls += 1
        self.by_node[node] = self.by_node.get(node, 0) + tot

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulated usage metrics as a dictionary."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "by_node": dict(self.by_node),
        }

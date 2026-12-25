"""Unit tests for configuration, provider abstraction, and token tracking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from deep_research_from_scratch.config import (
    ConfigurationError,
    ResearchConfig,
    TokenUsageTracker,
    get_chat_model,
    resolve_model_spec,
    validate_api_key,
)


def test_default_config_values(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "RESEARCH_MODEL",
        "SUPERVISOR_MODEL",
        "WRITER_MODEL",
        "SUMMARIZATION_MODEL",
        "COMPRESS_MODEL",
        "LLM_TEMPERATURE",
        "LLM_MAX_TOKENS",
        "LLM_MAX_RETRIES",
        "LLM_TIMEOUT_SECONDS",
        "MAX_RESEARCHER_ITERATIONS",
        "MAX_CONCURRENT_RESEARCHERS",
        "SEARCH_MAX_RESULTS",
        "SEARCH_MAX_RETRIES",
        "SEARCH_RETRY_BACKOFF_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = ResearchConfig.from_env()
    assert cfg.llm_provider == "google_genai"
    assert cfg.default_model == "gemini-3.1-flash-lite"
    assert cfg.max_researcher_iterations == 6
    assert cfg.max_concurrent_researchers == 3
    assert cfg.max_retries == 3
    assert cfg.timeout_seconds == 60.0


def test_config_provider_override_and_custom_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("WRITER_MODEL", "anthropic:claude-sonnet-4-20250514")
    monkeypatch.setenv("MAX_RESEARCHER_ITERATIONS", "4")
    monkeypatch.setenv("MAX_CONCURRENT_RESEARCHERS", "2")

    cfg = ResearchConfig.from_env()
    assert cfg.llm_provider == "openai"
    assert cfg.default_model == "gpt-4.1-mini"
    assert cfg.research_model == "gpt-4.1-mini"
    assert cfg.writer_model == "anthropic:claude-sonnet-4-20250514"
    assert cfg.max_researcher_iterations == 4
    assert cfg.max_concurrent_researchers == 2


def test_config_rejects_unsupported_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown_provider")
    with pytest.raises(ConfigurationError, match="Unsupported LLM_PROVIDER"):
        ResearchConfig.from_env()


def test_config_rejects_invalid_integer_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_RESEARCHER_ITERATIONS", "abc")
    with pytest.raises(ConfigurationError, match="must be an integer"):
        ResearchConfig.from_env()


def test_config_rejects_out_of_range_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_RESEARCHERS", "0")
    with pytest.raises(ConfigurationError, match="must be >= 1"):
        ResearchConfig.from_env()


def test_resolve_model_spec_handles_prefix_and_default() -> None:
    assert resolve_model_spec("openai:gpt-4.1", "google_genai") == ("openai", "gpt-4.1")
    assert resolve_model_spec("gemini-3.1-flash-lite", "google_genai") == (
        "google_genai",
        "gemini-3.1-flash-lite",
    )


def test_resolve_model_spec_rejects_empty_and_unknown() -> None:
    with pytest.raises(ConfigurationError):
        resolve_model_spec("", "google_genai")
    with pytest.raises(ConfigurationError):
        resolve_model_spec("openai:", "google_genai")
    with pytest.raises(ConfigurationError):
        resolve_model_spec("mistral:large", "google_genai")


def test_validate_api_key_missing_and_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        validate_api_key("openai")

    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        validate_api_key("openai")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    assert validate_api_key("openai") == "sk-test-123"


def test_get_chat_model_passes_retry_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_init_chat_model(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test-key")
    monkeypatch.setattr(
        "deep_research_from_scratch.config.init_chat_model",
        fake_init_chat_model,
    )

    result = get_chat_model(
        "anthropic:claude-sonnet-4-20250514",
        temperature=0.2,
        max_tokens=4096,
        max_retries=5,
        timeout=30.0,
    )
    assert result.model_provider == "anthropic"
    assert result.model == "claude-sonnet-4-20250514"
    assert captured["max_retries"] == 5
    assert captured["timeout"] == 30.0
    assert captured["max_tokens"] == 4096


def test_token_usage_tracker_accumulates_metadata() -> None:
    tracker = TokenUsageTracker()
    tracker.record(
        SimpleNamespace(usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}),
        node="supervisor",
    )
    tracker.record(
        SimpleNamespace(usage_metadata={"input_tokens": 200, "output_tokens": 80}),
        node="writer",
    )
    # Message without usage metadata should be ignored safely.
    tracker.record(SimpleNamespace(content="no usage"), node="noop")

    summary = tracker.to_dict()
    assert summary["calls"] == 2
    assert summary["input_tokens"] == 300
    assert summary["output_tokens"] == 130
    assert summary["total_tokens"] == 430
    assert summary["by_node"] == {"supervisor": 150, "writer": 280}

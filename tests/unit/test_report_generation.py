"""Unit tests for report generation, citation validation, and search utilities."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from deep_research_from_scratch import research_agent_full as full
from deep_research_from_scratch import utils
from deep_research_from_scratch.config import ConfigurationError
from tests.conftest import FakeChatModel


async def test_final_report_generation_returns_report_and_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_body = (
        "# Report\n\nFindings backed by [Example](https://example.com/source-1).\n\n"
        "### Sources\n[1] Example: https://example.com/source-1\n"
    )
    fake_writer = FakeChatModel(
        responses=[AIMessage(content=[{"type": "text", "text": report_body}])]
    )
    monkeypatch.setattr(full, "writer_model", fake_writer)

    result = await full.final_report_generation(
        {
            "research_brief": "Test topic",
            "notes": ["Source URL: https://example.com/source-1"],
            "raw_notes": [],
        }
    )
    assert result["final_report"] == report_body
    assert len(result["messages"]) == 1
    assert result["messages"][0].content.startswith("Here is the final report: ")


def test_extract_urls_deduplicates_and_strips_punctuation() -> None:
    text = (
        "See https://example.com/a, (https://example.com/b). "
        "Repeated https://example.com/a; and https://docs.python.org/3/."
    )
    assert utils.extract_urls(text) == [
        "https://example.com/a",
        "https://example.com/b",
        "https://docs.python.org/3/",
    ]


def test_validate_citations_identifies_verified_and_unverified() -> None:
    report = (
        "Claim one https://example.com/verified.\n"
        "Claim two https://example.com/hallucinated.\n\n"
        "### Sources\n"
        "[1] Verified: https://example.com/verified\n"
    )
    validation = utils.validate_citations(report, ["https://example.com/verified/"])
    assert validation["has_sources_section"] is True
    assert validation["verified_urls"] == ["https://example.com/verified"]
    assert validation["unverified_urls"] == ["https://example.com/hallucinated"]
    assert validation["verification_rate"] == 0.5


def test_get_today_str_is_cross_platform_and_nonempty() -> None:
    today = utils.get_today_str()
    assert isinstance(today, str)
    assert len(today) >= 8
    assert "%" not in today


def test_get_tavily_client_raises_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="TAVILY_API_KEY"):
        utils.get_tavily_client()


def test_tavily_search_multiple_retries_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FlakyTavily:
        def search(self, query: str, **kwargs) -> dict:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient 429")
            return {"results": [{"url": "https://example.com", "title": "Ex", "content": "ok"}]}

    monkeypatch.setenv("SEARCH_MAX_RETRIES", "2")
    monkeypatch.setenv("SEARCH_RETRY_BACKOFF_SECONDS", "0")
    monkeypatch.setattr(utils, "tavily_client", FlakyTavily())

    docs = utils.tavily_search_multiple(["langgraph"])
    assert attempts == 2
    assert len(docs) == 1
    assert docs[0]["results"][0]["url"] == "https://example.com"


def test_deduplicate_search_results_handles_duplicates_and_missing_keys() -> None:
    raw = [
        {
            "results": [
                {"url": "https://a.com", "title": "A1"},
                {"url": "https://a.com", "title": "A2"},
                {"title": "Missing URL"},
            ]
        },
        {},
        {"results": [{"url": "https://b.com", "title": "B1"}]},
    ]
    unique = utils.deduplicate_search_results(raw)
    assert list(unique.keys()) == ["https://a.com", "https://b.com"]
    assert unique["https://a.com"]["title"] == "A1"

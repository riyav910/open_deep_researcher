"""Unit tests for the single web researcher agent."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deep_research_from_scratch import research_agent as ra
from tests.conftest import FakeChatModel


def test_should_continue_routes_to_tool_node_when_tool_calls_present() -> None:
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "think_tool", "args": {"reflection": "ok"}, "id": "call_1"}],
    )
    assert ra.should_continue({"researcher_messages": [ai_msg]}) == "tool_node"


def test_should_continue_routes_to_compress_without_tool_calls() -> None:
    assert ra.should_continue({"researcher_messages": [AIMessage(content="done")]}) == "compress_research"
    assert ra.should_continue({"researcher_messages": []}) == "compress_research"


def test_llm_call_formats_date_in_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(responses=[AIMessage(content="ready")])
    monkeypatch.setattr(ra, "model_with_tools", fake_model)

    result = ra.llm_call({"researcher_messages": [HumanMessage(content="topic")]})
    assert result["researcher_messages"][0].content == "ready"
    sent_system_prompt = fake_model.calls[0][0].content
    assert "{date}" not in sent_system_prompt


def test_tool_node_executes_think_tool() -> None:
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "think_tool", "args": {"reflection": "Need primary sources."}, "id": "t1"}
        ],
    )
    result = ra.tool_node({"researcher_messages": [ai_msg]})
    tool_msg = result["researcher_messages"][0]
    assert isinstance(tool_msg, ToolMessage)
    assert tool_msg.name == "think_tool"
    assert "Need primary sources." in tool_msg.content


def test_tool_node_handles_unknown_tool_gracefully() -> None:
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "nonexistent_tool", "args": {}, "id": "t2"}],
    )
    result = ra.tool_node({"researcher_messages": [ai_msg]})
    tool_msg = result["researcher_messages"][0]
    assert isinstance(tool_msg, ToolMessage)
    assert "Unknown tool" in tool_msg.content


def test_tool_node_handles_tool_exception_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingTool:
        name = "tavily_search"

        def invoke(self, args: dict) -> str:
            raise RuntimeError("Tavily 503 outage")

    monkeypatch.setitem(ra.tools_by_name, "tavily_search", FailingTool())
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "tavily_search", "args": {"query": "test"}, "id": "t3"}],
    )
    result = ra.tool_node({"researcher_messages": [ai_msg]})
    tool_msg = result["researcher_messages"][0]
    assert "Error executing tool" in tool_msg.content
    assert "Tavily 503 outage" in tool_msg.content


def test_compress_research_formats_topic_and_extracts_list_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_compress = FakeChatModel(
        responses=[AIMessage(content=[{"type": "text", "text": "Compressed findings [1]."}])]
    )
    monkeypatch.setattr(ra, "compress_model", fake_compress)

    result = ra.compress_research(
        {
            "research_topic": "Battery recycling economics",
            "researcher_messages": [
                ToolMessage(content="Source 1: https://example.com/a", name="tavily_search", tool_call_id="1")
            ],
        }
    )
    assert result["compressed_research"] == "Compressed findings [1]."
    assert "https://example.com/a" in result["raw_notes"][0]
    human_prompt = fake_compress.calls[0][-1].content
    assert "Battery recycling economics" in human_prompt
    assert "{research_topic}" not in human_prompt

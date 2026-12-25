"""Unit tests for the user clarification and research brief generation nodes."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

from deep_research_from_scratch import research_agent_scope as scope
from deep_research_from_scratch.state_scope import ClarifyWithUser, ResearchQuestion
from tests.conftest import FakeChatModel


def test_empty_query_requests_clarification_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure no LLM is touched for empty input.
    monkeypatch.setattr(scope, "model", None)
    command = scope.clarify_with_user({"messages": [HumanMessage(content="   ")]})

    assert command.goto == END
    assert len(command.update["messages"]) == 1
    assert "research topic" in command.update["messages"][0].content.lower()


def test_ambiguous_query_routes_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(
        structured_result=ClarifyWithUser(
            need_clarification=True,
            question="Which industry and time horizon should I focus on?",
            verification="",
        )
    )
    monkeypatch.setattr(scope, "model", fake_model)

    command = scope.clarify_with_user({"messages": [HumanMessage(content="Research AI.")]})
    assert command.goto == END
    assert command.update["messages"][0].content == "Which industry and time horizon should I focus on?"


def test_clear_query_routes_to_write_research_brief(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(
        structured_result=ClarifyWithUser(
            need_clarification=False,
            question="",
            verification="Starting research on open-source LangGraph patterns.",
        )
    )
    monkeypatch.setattr(scope, "model", fake_model)

    command = scope.clarify_with_user(
        {"messages": [HumanMessage(content="Compare LangGraph multi-agent orchestration patterns in 2025.")]}
    )
    assert command.goto == "write_research_brief"
    assert "Starting research" in command.update["messages"][0].content


def test_clarify_json_fallback_handles_list_content(monkeypatch: pytest.MonkeyPatch) -> None:
    json_payload = (
        '{"need_clarification": false, "question": "", '
        '"verification": "Proceeding with your requested comparison."}'
    )
    fake_model = FakeChatModel(
        structured_exc=RuntimeError("structured output unsupported"),
        responses=[AIMessage(content=[{"type": "text", "text": f"Here is the JSON: {json_payload}"}])],
    )
    monkeypatch.setattr(scope, "model", fake_model)

    command = scope.clarify_with_user(
        {"messages": [HumanMessage(content="Compare SQLite and Postgres for checkpoints.")]}
    )
    assert command.goto == "write_research_brief"
    assert command.update["messages"][0].content == "Proceeding with your requested comparison."


def test_clarify_ultimate_fallback_does_not_leak_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(
        structured_exc=RuntimeError("secret internal failure"),
        invoke_exc=RuntimeError("secret internal failure"),
    )
    monkeypatch.setattr(scope, "model", fake_model)

    command = scope.clarify_with_user({"messages": [HumanMessage(content="Compare EVs.")]})
    assert command.goto == END
    text = command.update["messages"][0].content
    assert "Traceback" not in text
    assert "secret internal failure" not in text


def test_write_research_brief_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(
        structured_result=ResearchQuestion(
            research_brief="Compare safety benchmarks for top open-weights LLMs."
        )
    )
    monkeypatch.setattr(scope, "model", fake_model)

    result = scope.write_research_brief(
        {"messages": [HumanMessage(content="Compare open-weights LLM safety.")]}
    )
    assert result["research_brief"] == "Compare safety benchmarks for top open-weights LLMs."
    assert len(result["supervisor_messages"]) == 1
    assert result["supervisor_messages"][0].content.startswith("Compare safety benchmarks")


def test_write_research_brief_falls_back_to_user_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(
        structured_exc=RuntimeError("boom"),
        invoke_exc=RuntimeError("boom"),
    )
    monkeypatch.setattr(scope, "model", fake_model)

    result = scope.write_research_brief(
        {"messages": [HumanMessage(content="Analyze WebAssembly server runtimes.")]}
    )
    assert "Analyze WebAssembly server runtimes." in result["research_brief"]

"""Integration tests for LangGraph routing across scoping and research subgraphs."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from deep_research_from_scratch import research_agent as ra
from deep_research_from_scratch import research_agent_scope as scope
from deep_research_from_scratch.state_scope import ClarifyWithUser, ResearchQuestion
from tests.conftest import FakeChatModel


def test_scope_graph_stops_when_clarification_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(
        structured_result=ClarifyWithUser(
            need_clarification=True,
            question="Please specify the target region.",
            verification="",
        )
    )
    monkeypatch.setattr(scope, "model", fake_model)

    final_state = scope.scope_research.invoke(
        {"messages": [HumanMessage(content="Best solar subsidies?")]}
    )
    assert "research_brief" not in final_state or not final_state.get("research_brief")
    assert final_state["messages"][-1].content == "Please specify the target region."


def test_scope_graph_generates_brief_when_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    class SequentialStructuredModel:
        def __init__(self) -> None:
            self._results = [
                ClarifyWithUser(
                    need_clarification=False,
                    question="",
                    verification="Understood — starting research.",
                ),
                ResearchQuestion(
                    research_brief="Compare solar subsidies across Germany and the US."
                ),
            ]

        def with_structured_output(self, schema):
            result = self._results.pop(0)
            return FakeChatModel(structured_result=result).with_structured_output(schema)

    monkeypatch.setattr(scope, "model", SequentialStructuredModel())

    final_state = scope.scope_research.invoke(
        {"messages": [HumanMessage(content="Compare solar subsidies in Germany and the US.")]}
    )
    assert final_state["research_brief"] == "Compare solar subsidies across Germany and the US."
    assert len(final_state["supervisor_messages"]) == 1


def test_researcher_graph_executes_tool_loop_and_compresses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "think_tool", "args": {"reflection": "Check sources first."}, "id": "r1"}
        ],
    )
    final_ai_msg = AIMessage(content="Sufficient evidence gathered.")

    monkeypatch.setattr(ra, "model_with_tools", FakeChatModel(responses=[tool_call_msg, final_ai_msg]))
    monkeypatch.setattr(
        ra,
        "compress_model",
        FakeChatModel(responses=[AIMessage(content="Compressed research summary.")]),
    )

    output = ra.researcher_agent.invoke(
        {
            "researcher_messages": [HumanMessage(content="Evaluate LangGraph checkpointing")],
            "research_topic": "Evaluate LangGraph checkpointing",
        }
    )
    assert output["compressed_research"] == "Compressed research summary."
    assert output["raw_notes"]

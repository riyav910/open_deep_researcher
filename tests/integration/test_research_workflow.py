"""End-to-end integration tests for the full multi-agent deep research workflow."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from deep_research_from_scratch import multi_agent_supervisor as sup
from deep_research_from_scratch import research_agent_full as full
from deep_research_from_scratch import research_agent_scope as scope
from deep_research_from_scratch.state_scope import ClarifyWithUser, ResearchQuestion
from tests.conftest import FakeChatModel


async def test_full_workflow_end_to_end_with_mocked_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Scoping model: skip clarification, then return research brief.
    class ScopeModel:
        def __init__(self) -> None:
            self._queue = [
                ClarifyWithUser(
                    need_clarification=False,
                    question="",
                    verification="Starting deep research.",
                ),
                ResearchQuestion(research_brief="Compare Rust and Go for CLI tooling."),
            ]

        def with_structured_output(self, schema):
            return FakeChatModel(structured_result=self._queue.pop(0)).with_structured_output(schema)

    # 2. Supervisor model: delegate two parallel subtopics, then signal completion.
    sup_responses = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "ConductResearch", "args": {"research_topic": "Rust CLI ecosystem"}, "id": "c1"},
                {"name": "ConductResearch", "args": {"research_topic": "Go CLI ecosystem"}, "id": "c2"},
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "ResearchComplete", "args": {}, "id": "done"}],
        ),
    ]

    # 3. Sub-researcher stub.
    class FakeResearcher:
        async def ainvoke(self, payload: dict) -> dict:
            topic = payload["research_topic"]
            return {
                "compressed_research": f"{topic}: solid findings [1]. Source: https://example.com/{topic.split()[0].lower()}",
                "raw_notes": [f"https://example.com/{topic.split()[0].lower()}"],
            }

    # 4. Writer model.
    final_md = (
        "# Rust vs Go for CLI Tooling\n\n"
        "Both ecosystems are mature [1](https://example.com/rust) [2](https://example.com/go).\n\n"
        "### Sources\n"
        "[1] Rust: https://example.com/rust\n"
        "[2] Go: https://example.com/go\n"
    )

    monkeypatch.setattr(scope, "model", ScopeModel())
    monkeypatch.setattr(sup, "supervisor_model_with_tools", FakeChatModel(responses=sup_responses))
    monkeypatch.setattr(sup, "researcher_agent", FakeResearcher())
    monkeypatch.setattr(full, "writer_model", FakeChatModel(responses=[AIMessage(content=final_md)]))

    graph = full.build_full_graph()
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Compare Rust and Go for CLI tooling.")]}
    )

    assert result["research_brief"] == "Compare Rust and Go for CLI tooling."
    assert result["final_report"] == final_md
    assert len(result["notes"]) == 2
    assert "### Sources" in result["final_report"]


async def test_full_graph_supports_checkpointer_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.checkpoint.memory import MemorySaver

    monkeypatch.setattr(
        scope,
        "model",
        FakeChatModel(
            structured_result=ClarifyWithUser(
                need_clarification=True,
                question="Do you want performance benchmarks or developer ergonomics?",
                verification="",
            )
        ),
    )

    checkpointer = MemorySaver()
    graph = full.build_full_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "test-thread-1"}}

    first_run = await graph.ainvoke(
        {"messages": [HumanMessage(content="Compare Rust and Go.")]},
        config=config,
    )
    assert "benchmarks" in first_run["messages"][-1].content

    saved_state = graph.get_state(config)
    assert saved_state.values["messages"]

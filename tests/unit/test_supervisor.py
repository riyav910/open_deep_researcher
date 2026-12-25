"""Unit tests for the multi-agent supervisor node and parallel execution."""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END

from deep_research_from_scratch import multi_agent_supervisor as sup
from tests.conftest import FakeChatModel


def test_get_notes_from_tool_calls_excludes_think_tool() -> None:
    messages = [
        ToolMessage(content="Internal reflection", name="think_tool", tool_call_id="1"),
        ToolMessage(content="Finding A", name="ConductResearch", tool_call_id="2"),
        ToolMessage(content=[{"type": "text", "text": "Finding B"}], name="ConductResearch", tool_call_id="3"),
    ]
    assert sup.get_notes_from_tool_calls(messages) == ["Finding A", "Finding B"]


async def test_supervisor_increments_iteration_count(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = FakeChatModel(responses=[AIMessage(content="planning")])
    monkeypatch.setattr(sup, "supervisor_model_with_tools", fake_model)

    cmd = await sup.supervisor(
        {"supervisor_messages": [HumanMessage(content="brief")], "research_iterations": 2}
    )
    assert cmd.goto == "supervisor_tools"
    assert cmd.update["research_iterations"] == 3


async def test_supervisor_tools_ends_on_iteration_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sup, "max_researcher_iterations", 3)
    msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "ConductResearch", "args": {"research_topic": "Subtopic"}, "id": "c1"}
        ],
    )
    cmd = await sup.supervisor_tools(
        {
            "supervisor_messages": [
                ToolMessage(content="Prior finding", name="ConductResearch", tool_call_id="0"),
                msg,
            ],
            "research_iterations": 3,
            "research_brief": "Test brief",
        }
    )
    assert cmd.goto == END
    assert cmd.update["notes"] == ["Prior finding"]


async def test_supervisor_tools_ends_on_research_complete() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[{"name": "ResearchComplete", "args": {}, "id": "done1"}],
    )
    cmd = await sup.supervisor_tools(
        {
            "supervisor_messages": [
                ToolMessage(content="Complete finding", name="ConductResearch", tool_call_id="0"),
                msg,
            ],
            "research_iterations": 1,
            "research_brief": "Test brief",
        }
    )
    assert cmd.goto == END
    assert cmd.update["notes"] == ["Complete finding"]


async def test_supervisor_tools_runs_parallel_researchers_with_concurrency_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = 0
    peak_active = 0

    class FakeResearcher:
        async def ainvoke(self, payload: dict) -> dict:
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            topic = payload["research_topic"]
            return {
                "compressed_research": f"Summary for {topic}",
                "raw_notes": [f"Raw for {topic}"],
            }

    monkeypatch.setattr(sup, "max_concurrent_researchers", 2)
    monkeypatch.setattr(sup, "researcher_agent", FakeResearcher())

    msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "ConductResearch", "args": {"research_topic": "Topic A"}, "id": "1"},
            {"name": "ConductResearch", "args": {"research_topic": "Topic B"}, "id": "2"},
            {"name": "ConductResearch", "args": {"research_topic": "Topic C"}, "id": "3"},
        ],
    )
    cmd = await sup.supervisor_tools(
        {"supervisor_messages": [msg], "research_iterations": 1, "research_brief": "Brief"}
    )
    assert cmd.goto == "supervisor"
    assert peak_active == 2
    assert len(cmd.update["supervisor_messages"]) == 3
    contents = [m.content for m in cmd.update["supervisor_messages"]]
    assert contents == ["Summary for Topic A", "Summary for Topic B", "Summary for Topic C"]


async def test_supervisor_tools_isolates_sub_researcher_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PartiallyFailingResearcher:
        async def ainvoke(self, payload: dict) -> dict:
            topic = payload["research_topic"]
            if topic == "Failing":
                raise RuntimeError("Upstream timeout")
            return {"compressed_research": f"OK: {topic}", "raw_notes": [topic]}

    monkeypatch.setattr(sup, "researcher_agent", PartiallyFailingResearcher())

    msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "ConductResearch", "args": {"research_topic": "Good"}, "id": "1"},
            {"name": "ConductResearch", "args": {"research_topic": "Failing"}, "id": "2"},
        ],
    )
    cmd = await sup.supervisor_tools(
        {"supervisor_messages": [msg], "research_iterations": 1, "research_brief": "Brief"}
    )
    assert cmd.goto == "supervisor"
    messages = cmd.update["supervisor_messages"]
    assert messages[0].content == "OK: Good"
    assert "Error conducting research" in messages[1].content
    assert "Upstream timeout" in messages[1].content

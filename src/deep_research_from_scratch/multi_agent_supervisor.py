"""Multi-agent supervisor for coordinating parallel research agents.

The supervisor decomposes a research brief into independent sub-topics,
delegates them concurrently (bounded by ``max_concurrent_researchers``),
reflects on progress, and aggregates compressed findings for report writing.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, cast

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
)
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from typing_extensions import Literal

from deep_research_from_scratch.config import ResearchConfig, get_chat_model
from deep_research_from_scratch.prompts import lead_researcher_prompt
from deep_research_from_scratch.research_agent import researcher_agent
from deep_research_from_scratch.state_multi_agent_supervisor import (
    ConductResearch,
    ResearchComplete,
    SupervisorState,
)
from deep_research_from_scratch.utils import (
    extract_text_content,
    get_today_str,
    think_tool,
)

logger = logging.getLogger(__name__)


def get_notes_from_tool_calls(messages: list[BaseMessage]) -> list[str]:
    """Extract research findings from ``ConductResearch`` ToolMessages.

    Excludes internal ``think_tool`` reflections so only substantive sub-agent
    findings are forwarded to final report generation.

    Args:
        messages: Supervisor conversation history.

    Returns:
        List of extracted research note strings.
    """
    notes_list: list[str] = []
    for tool_msg in filter_messages(messages, include_types="tool"):
        if getattr(tool_msg, "name", None) == "think_tool":
            continue
        notes_list.append(extract_text_content(tool_msg.content))
    return notes_list


# Ensure async compatibility for Jupyter environments
try:
    import nest_asyncio

    try:
        from IPython import get_ipython

        if get_ipython() is not None:
            nest_asyncio.apply()
    except ImportError:
        pass
except ImportError:
    pass


# ===== CONFIGURATION =====

SUPERVISOR_TOOLS = [ConductResearch, ResearchComplete, think_tool]

# Optional module-level overrides (lazy-initialized when None; patchable in tests).
supervisor_model: Any = None
supervisor_model_with_tools: Any = None

# Default runtime limits (overridable via environment variables in ResearchConfig).
max_researcher_iterations = 6
max_concurrent_researchers = 3


def _get_supervisor_model_with_tools() -> Any:
    """Return the supervisor model with tools bound, initializing lazily."""
    global supervisor_model, supervisor_model_with_tools
    if supervisor_model_with_tools is None:
        if supervisor_model is None:
            cfg = ResearchConfig.from_env()
            supervisor_model = get_chat_model(cfg.supervisor_model)
        supervisor_model_with_tools = supervisor_model.bind_tools(SUPERVISOR_TOOLS)
    return supervisor_model_with_tools


# ===== SUPERVISOR NODES =====


async def supervisor(state: SupervisorState) -> Command[Literal["supervisor_tools"]]:
    """Coordinate research activities and decide next delegation or completion."""
    supervisor_messages = list(state.get("supervisor_messages", []))
    system_message = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=max_concurrent_researchers,
        max_researcher_iterations=max_researcher_iterations,
    )
    messages = [SystemMessage(content=system_message)] + supervisor_messages

    response = await _get_supervisor_model_with_tools().ainvoke(messages)

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": state.get("research_iterations", 0) + 1,
        },
    )


async def _run_sub_researcher(
    topic: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    """Invoke a single researcher subgraph while respecting the concurrency limit."""
    async with semaphore:
        payload = cast(
            Any,
            {
                "researcher_messages": [HumanMessage(content=topic)],
                "research_topic": topic,
            },
        )
        return await researcher_agent.ainvoke(payload)


async def supervisor_tools(
    state: SupervisorState,
) -> Command[Literal["supervisor", "__end__"]]:
    """Execute supervisor decisions, launch parallel researchers, or terminate."""
    supervisor_messages = list(state.get("supervisor_messages", []))
    research_iterations = state.get("research_iterations", 0)
    if not supervisor_messages:
        return Command(
            goto="__end__",
            update={"notes": [], "research_brief": state.get("research_brief", "")},
        )

    most_recent_message = supervisor_messages[-1]
    tool_calls = getattr(most_recent_message, "tool_calls", None) or []

    tool_messages: list[ToolMessage] = []
    all_raw_notes: list[str] = []
    next_step: Literal["supervisor", "__end__"] = "supervisor"
    should_end = False

    exceeded_iterations = research_iterations >= max_researcher_iterations
    no_tool_calls = not tool_calls
    research_complete = any(tc["name"] == "ResearchComplete" for tc in tool_calls)

    if exceeded_iterations or no_tool_calls or research_complete:
        should_end = True
        next_step = "__end__"
    else:
        try:
            think_tool_calls = [tc for tc in tool_calls if tc["name"] == "think_tool"]
            conduct_research_calls = [
                tc for tc in tool_calls if tc["name"] == "ConductResearch"
            ]

            for tool_call in think_tool_calls:
                observation = think_tool.invoke(tool_call["args"])
                tool_messages.append(
                    ToolMessage(
                        content=str(observation),
                        name=tool_call["name"],
                        tool_call_id=tool_call["id"],
                    )
                )

            if conduct_research_calls:
                semaphore = asyncio.Semaphore(max(1, max_concurrent_researchers))
                coros = [
                    _run_sub_researcher(tc["args"]["research_topic"], semaphore)
                    for tc in conduct_research_calls
                ]
                tool_results = await asyncio.gather(*coros, return_exceptions=True)

                for result, tool_call in zip(tool_results, conduct_research_calls):
                    if isinstance(result, BaseException):
                        logger.warning(
                            "Sub-researcher failed for topic=%r: %s",
                            tool_call["args"].get("research_topic", ""),
                            result,
                        )
                        content = f"Error conducting research: {result}"
                    else:
                        content = result.get(
                            "compressed_research", "Error synthesizing research report"
                        )
                        all_raw_notes.append("\n".join(result.get("raw_notes", [])))

                    tool_messages.append(
                        ToolMessage(
                            content=content,
                            name=tool_call["name"],
                            tool_call_id=tool_call["id"],
                        )
                    )
        except Exception as exc:
            logger.exception("Unhandled error in supervisor_tools: %s", exc)
            should_end = True
            next_step = "__end__"

    if should_end:
        return Command(
            goto=next_step,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", ""),
            },
        )
    return Command(
        goto=next_step,
        update={
            "supervisor_messages": tool_messages,
            "raw_notes": all_raw_notes,
        },
    )


# ===== GRAPH CONSTRUCTION =====

supervisor_builder = StateGraph(SupervisorState)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")
supervisor_agent = supervisor_builder.compile()

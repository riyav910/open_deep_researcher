"""Research agent implementation with web search and reflection.

This module implements an iterative researcher agent that executes Tavily web
searches, records deliberate reflections via ``think_tool``, and compresses
findings into a citation-preserving summary.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
)
from langgraph.graph import END, START, StateGraph
from typing_extensions import Literal

from deep_research_from_scratch.config import ResearchConfig, get_chat_model
from deep_research_from_scratch.prompts import (
    compress_research_human_message,
    compress_research_system_prompt,
    research_agent_prompt,
)
from deep_research_from_scratch.state_research import (
    ResearcherOutputState,
    ResearcherState,
)
from deep_research_from_scratch.utils import (
    extract_text_content,
    get_today_str,
    tavily_search,
    think_tool,
)

logger = logging.getLogger(__name__)

# ===== TOOL CONFIGURATION =====

tools = [tavily_search, think_tool]
tools_by_name = {t.name: t for t in tools}

# Optional module-level overrides (lazy-initialized when None; patchable in tests).
model: Any = None
model_with_tools: Any = None
compress_model: Any = None


def _get_model_with_tools() -> Any:
    """Return the research model with tools bound, initializing lazily."""
    global model, model_with_tools
    if model_with_tools is None:
        if model is None:
            cfg = ResearchConfig.from_env()
            model = get_chat_model(cfg.research_model)
        model_with_tools = model.bind_tools(tools)
    return model_with_tools


def _get_compress_model() -> Any:
    """Return the compression model, initializing lazily."""
    global compress_model
    if compress_model is None:
        cfg = ResearchConfig.from_env()
        compress_model = get_chat_model(cfg.compress_model, max_tokens=cfg.max_tokens)
    return compress_model


# ===== AGENT NODES =====


def llm_call(state: ResearcherState) -> dict[str, Any]:
    """Analyze current state and decide whether to call tools or finish."""
    system_prompt = research_agent_prompt.format(date=get_today_str())
    response = _get_model_with_tools().invoke(
        [SystemMessage(content=system_prompt)] + list(state.get("researcher_messages", []))
    )
    return {"researcher_messages": [response]}


def tool_node(state: ResearcherState) -> dict[str, Any]:
    """Execute all tool calls from the latest LLM response safely."""
    tool_calls = getattr(state["researcher_messages"][-1], "tool_calls", None) or []
    tool_outputs: list[ToolMessage] = []

    for tool_call in tool_calls:
        name = tool_call["name"]
        tool_call_id = tool_call["id"]
        target_tool = tools_by_name.get(name)
        if target_tool is None:
            logger.warning("Unknown tool requested by researcher: %s", name)
            observation = f"Error: Unknown tool '{name}'."
        else:
            try:
                observation = target_tool.invoke(tool_call["args"])
            except Exception as exc:
                logger.exception("Tool %s failed during researcher execution: %s", name, exc)
                observation = f"Error executing tool '{name}': {exc}"

        tool_outputs.append(
            ToolMessage(
                content=str(observation),
                name=name,
                tool_call_id=tool_call_id,
            )
        )

    return {"researcher_messages": tool_outputs}


def compress_research(state: ResearcherState) -> dict[str, Any]:
    """Compress gathered research findings into a citation-ready summary."""
    system_message = compress_research_system_prompt.format(date=get_today_str())
    human_message = compress_research_human_message.format(
        research_topic=state.get("research_topic", "")
    )
    messages = (
        [SystemMessage(content=system_message)]
        + list(state.get("researcher_messages", []))
        + [HumanMessage(content=human_message)]
    )
    response = _get_compress_model().invoke(messages)

    raw_notes = [
        extract_text_content(m.content)
        for m in filter_messages(
            state.get("researcher_messages", []),
            include_types=["tool", "ai"],
        )
    ]

    return {
        "compressed_research": extract_text_content(response.content),
        "raw_notes": ["\n".join(raw_notes)],
    }


# ===== ROUTING LOGIC =====


def should_continue(state: ResearcherState) -> Literal["tool_node", "compress_research"]:
    """Route to tool execution if tool calls were made, else compress findings."""
    messages = state.get("researcher_messages", [])
    if not messages:
        return "compress_research"
    last_message = messages[-1]
    if getattr(last_message, "tool_calls", None):
        return "tool_node"
    return "compress_research"


# ===== GRAPH CONSTRUCTION =====

agent_builder = StateGraph(ResearcherState, output_schema=ResearcherOutputState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_node("compress_research", compress_research)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node": "tool_node",
        "compress_research": "compress_research",
    },
)
agent_builder.add_edge("tool_node", "llm_call")
agent_builder.add_edge("compress_research", END)

researcher_agent = agent_builder.compile()

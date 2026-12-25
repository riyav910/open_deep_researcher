"""Research agent with Model Context Protocol (MCP) filesystem integration.

This module implements a research loop over local documents exposed via an
MCP filesystem server, supporting async tool execution and WSL/Windows path
normalization.
"""

from __future__ import annotations

import logging
import platform
from typing import Any

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from typing_extensions import Literal

from deep_research_from_scratch.config import ResearchConfig, get_chat_model
from deep_research_from_scratch.prompts import (
    compress_research_human_message,
    compress_research_system_prompt,
    research_agent_prompt_with_mcp,
)
from deep_research_from_scratch.state_research import (
    ResearcherOutputState,
    ResearcherState,
)
from deep_research_from_scratch.utils import (
    convert_path_for_mcp,
    extract_text_content,
    get_current_dir,
    get_today_str,
    think_tool,
)

logger = logging.getLogger(__name__)

# ===== MCP CONFIGURATION =====

files_path = convert_path_for_mcp(get_current_dir() / "files")

if platform.system() == "Linux" and "microsoft" in platform.release().lower():
    mcp_command = "cmd.exe"
    mcp_args = ["/c", "npx", "-y", "@modelcontextprotocol/server-filesystem", files_path]
else:
    mcp_command = "npx"
    mcp_args = ["-y", "@modelcontextprotocol/server-filesystem", files_path]

mcp_config: dict[str, Any] = {
    "filesystem": {
        "command": mcp_command,
        "args": mcp_args,
        "transport": "stdio",
    }
}

# Optional module-level caches (lazy-initialized when None; patchable in tests).
_client: Any = None
model: Any = None
compress_model: Any = None


def get_mcp_client() -> Any:
    """Get or initialize the MCP client lazily for LangGraph Platform compatibility."""
    global _client
    if _client is None:
        _client = MultiServerMCPClient(mcp_config)
    return _client


def _get_model() -> Any:
    """Return the MCP research model, initializing lazily."""
    global model
    if model is None:
        cfg = ResearchConfig.from_env()
        model = get_chat_model(cfg.research_model)
    return model


def _get_compress_model() -> Any:
    """Return the compression model, initializing lazily."""
    global compress_model
    if compress_model is None:
        cfg = ResearchConfig.from_env()
        compress_model = get_chat_model(cfg.compress_model, max_tokens=cfg.max_tokens)
    return compress_model


# ===== AGENT NODES =====


async def llm_call(state: ResearcherState) -> dict[str, Any]:
    """Retrieve MCP tools, bind them to the model, and decide the next action."""
    client = get_mcp_client()
    mcp_tools = await client.get_tools()
    tools = list(mcp_tools) + [think_tool]
    model_with_tools = _get_model().bind_tools(tools)

    system_prompt = research_agent_prompt_with_mcp.format(date=get_today_str())
    response = model_with_tools.invoke(
        [SystemMessage(content=system_prompt)] + list(state.get("researcher_messages", []))
    )
    return {"researcher_messages": [response]}


async def tool_node(state: ResearcherState) -> dict[str, Any]:
    """Execute MCP and reflection tool calls safely."""
    tool_calls = getattr(state["researcher_messages"][-1], "tool_calls", None) or []
    client = get_mcp_client()
    mcp_tools = await client.get_tools()
    tools = list(mcp_tools) + [think_tool]
    tools_by_name = {t.name: t for t in tools}

    tool_outputs: list[ToolMessage] = []
    for tool_call in tool_calls:
        name = tool_call["name"]
        tool_call_id = tool_call["id"]
        target_tool = tools_by_name.get(name)
        if target_tool is None:
            logger.warning("Unknown MCP tool requested: %s", name)
            observation = f"Error: Unknown tool '{name}'."
        else:
            try:
                if name == "think_tool":
                    observation = target_tool.invoke(tool_call["args"])
                else:
                    observation = await target_tool.ainvoke(tool_call["args"])
            except Exception as exc:
                logger.exception("MCP tool %s failed: %s", name, exc)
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
    """Compress MCP research findings into a citation-preserving summary."""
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

agent_builder_mcp = StateGraph(ResearcherState, output_schema=ResearcherOutputState)
agent_builder_mcp.add_node("llm_call", llm_call)
agent_builder_mcp.add_node("tool_node", tool_node)
agent_builder_mcp.add_node("compress_research", compress_research)
agent_builder_mcp.add_edge(START, "llm_call")
agent_builder_mcp.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node": "tool_node",
        "compress_research": "compress_research",
    },
)
agent_builder_mcp.add_edge("tool_node", "llm_call")
agent_builder_mcp.add_edge("compress_research", END)

agent_mcp = agent_builder_mcp.compile()

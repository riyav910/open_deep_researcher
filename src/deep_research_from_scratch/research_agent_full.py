"""Full multi-agent research system.

Integrates all phases of the deep research workflow:
1. User clarification and scoping.
2. Research brief generation.
3. Parallel multi-agent research supervision.
4. Source-grounded final report generation with citation verification logging.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from deep_research_from_scratch.config import ResearchConfig, get_chat_model
from deep_research_from_scratch.multi_agent_supervisor import supervisor_agent
from deep_research_from_scratch.prompts import final_report_generation_prompt
from deep_research_from_scratch.research_agent_scope import (
    clarify_with_user,
    write_research_brief,
)
from deep_research_from_scratch.state_scope import AgentInputState, AgentState
from deep_research_from_scratch.utils import (
    extract_text_content,
    extract_urls,
    get_today_str,
    validate_citations,
)

logger = logging.getLogger(__name__)

# Optional module-level override (lazy-initialized when None; patchable in tests).
writer_model: Any = None


def _get_writer_model() -> Any:
    """Return the final report writer model, initializing lazily."""
    global writer_model
    if writer_model is None:
        cfg = ResearchConfig.from_env()
        writer_model = get_chat_model(cfg.writer_model, max_tokens=cfg.max_tokens)
    return writer_model


# ===== FINAL REPORT GENERATION =====


async def final_report_generation(state: AgentState) -> dict[str, Any]:
    """Synthesize all research findings into a comprehensive final report."""
    notes = state.get("notes", [])
    findings = "\n".join(notes)

    prompt = final_report_generation_prompt.format(
        research_brief=state.get("research_brief", ""),
        findings=findings,
        date=get_today_str(),
    )

    final_report = await _get_writer_model().ainvoke([HumanMessage(content=prompt)])
    report_text = extract_text_content(final_report.content)

    known_urls = extract_urls("\n".join(state.get("raw_notes", [])) + "\n" + findings)
    if known_urls or report_text:
        validation = validate_citations(report_text, known_urls)
        logger.info(
            "Report generated: cited=%d verified=%d unverified=%d verification_rate=%.2f has_sources=%s",
            len(validation["cited_urls"]),
            len(validation["verified_urls"]),
            len(validation["unverified_urls"]),
            validation["verification_rate"],
            validation["has_sources_section"],
        )

    return {
        "final_report": report_text,
        "messages": [AIMessage(content="Here is the final report: " + report_text)],
    }


# ===== GRAPH CONSTRUCTION =====


def build_full_graph(checkpointer: Any = None) -> Any:
    """Build and compile the end-to-end deep research workflow.

    Args:
        checkpointer: Optional LangGraph checkpointer (e.g., ``MemorySaver`` or
            ``SqliteSaver``) for resuming interrupted research sessions.
            Leave as ``None`` when deploying to LangGraph Platform/Studio.

    Returns:
        Compiled LangGraph workflow.
    """
    builder = StateGraph(AgentState, input_schema=AgentInputState)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("write_research_brief", write_research_brief)
    builder.add_node("supervisor_subgraph", supervisor_agent)
    builder.add_node("final_report_generation", final_report_generation)

    builder.add_edge(START, "clarify_with_user")
    builder.add_edge("write_research_brief", "supervisor_subgraph")
    builder.add_edge("supervisor_subgraph", "final_report_generation")
    builder.add_edge("final_report_generation", END)

    return builder.compile(checkpointer=checkpointer)


agent = build_full_graph()

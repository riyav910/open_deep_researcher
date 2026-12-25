"""User clarification and research brief generation.

This module implements the scoping phase of the research workflow, where we:
1. Assess whether the user's request is empty, ambiguous, or ready for research.
2. Generate a detailed research brief from the conversation history.

Structured outputs make routing decisions deterministic, with safe JSON
fallback parsing when a provider returns unstructured text.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, get_buffer_string
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from typing_extensions import Literal

from deep_research_from_scratch.config import ResearchConfig, get_chat_model
from deep_research_from_scratch.prompts import (
    clarify_with_user_instructions,
    transform_messages_into_research_topic_prompt,
)
from deep_research_from_scratch.state_scope import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    ResearchQuestion,
)
from deep_research_from_scratch.utils import extract_text_content, get_today_str

logger = logging.getLogger(__name__)

# Optional module-level model override (lazy-initialized when None; patchable in tests).
model: Any = None


def _get_model() -> Any:
    """Return the scoping model, initializing lazily from config."""
    global model
    if model is None:
        cfg = ResearchConfig.from_env()
        model = get_chat_model(cfg.default_model)
    return model


def _parse_json_object(content: Any) -> dict[str, Any] | None:
    """Extract and decode the first JSON object found in LLM output."""
    text = extract_text_content(content)
    if "{" not in text or "}" not in text:
        return None
    json_str = text[text.find("{") : text.rfind("}") + 1]
    data = json.loads(json_str)
    return data if isinstance(data, dict) else None


def _has_user_content(messages: list[Any]) -> bool:
    """Return True if message history contains any non-whitespace content."""
    return any(extract_text_content(getattr(m, "content", "")).strip() for m in messages)


# ===== WORKFLOW NODES =====


def clarify_with_user(
    state: AgentState,
) -> Command[Literal["write_research_brief", "__end__"]]:
    """Determine if the user's request contains sufficient detail to start research.

    Uses structured output to make deterministic decisions and routes either to
    research brief generation or back to the user with a clarifying question.
    """
    messages = list(state.get("messages", []))
    if not _has_user_content(messages):
        return Command(
            goto="__end__",
            update={
                "messages": [
                    AIMessage(
                        content=(
                            "Please provide a research topic or question so I can "
                            "scope and begin your research."
                        )
                    )
                ]
            },
        )

    active_model = _get_model()
    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages=messages),
        date=get_today_str(),
    )

    response: ClarifyWithUser | None = None
    try:
        structured_output_model = active_model.with_structured_output(ClarifyWithUser)
        response = structured_output_model.invoke([HumanMessage(content=prompt_content)])
    except Exception as exc:
        logger.warning("Structured clarification failed; attempting JSON fallback: %s", exc)

    if response is None:
        try:
            raw_response = active_model.invoke([HumanMessage(content=prompt_content)])
            data = _parse_json_object(raw_response.content)
            if data is not None:
                response = ClarifyWithUser(
                    need_clarification=bool(data.get("need_clarification", True)),
                    question=str(
                        data.get("question", "Could you please clarify your request?")
                    ),
                    verification=str(data.get("verification", "")),
                )
        except Exception as exc:
            logger.exception("JSON fallback clarification failed: %s", exc)

    if response is None:
        response = ClarifyWithUser(
            need_clarification=True,
            question=(
                "Could you please provide a bit more detail about your research "
                "topic, scope, and desired output format?"
            ),
            verification="",
        )

    if response.need_clarification:
        return Command(
            goto="__end__",
            update={"messages": [AIMessage(content=response.question)]},
        )
    return Command(
        goto="write_research_brief",
        update={"messages": [AIMessage(content=response.verification)]},
    )


def write_research_brief(state: AgentState) -> dict[str, Any]:
    """Transform the conversation history into a comprehensive research brief.

    Uses structured output with a JSON fallback to guarantee a brief is produced.
    """
    messages = list(state.get("messages", []))
    active_model = _get_model()
    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(messages),
        date=get_today_str(),
    )

    response: ResearchQuestion | None = None
    try:
        structured_output_model = active_model.with_structured_output(ResearchQuestion)
        response = structured_output_model.invoke([HumanMessage(content=prompt_content)])
    except Exception as exc:
        logger.warning("Structured brief generation failed; attempting JSON fallback: %s", exc)

    if response is None:
        try:
            raw_response = active_model.invoke([HumanMessage(content=prompt_content)])
            data = _parse_json_object(raw_response.content)
            if data is not None and data.get("research_brief"):
                response = ResearchQuestion(research_brief=str(data["research_brief"]))
        except Exception as exc:
            logger.exception("JSON fallback brief generation failed: %s", exc)

    if response is None or not response.research_brief.strip():
        fallback_topic = (
            get_buffer_string(messages).strip() or "Research on requested topic"
        )
        response = ResearchQuestion(research_brief=fallback_topic)

    return {
        "research_brief": response.research_brief,
        "supervisor_messages": [HumanMessage(content=f"{response.research_brief}.")],
    }


# ===== GRAPH CONSTRUCTION =====

deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", END)

scope_research = deep_researcher_builder.compile()

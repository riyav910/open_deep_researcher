"""State definitions and Pydantic schemas for the research agent.

Defines the state objects and structured output schemas used by the
single-agent and MCP researcher workflows.
"""

import operator

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import Annotated, List, Sequence, TypedDict

# ===== STATE DEFINITIONS =====


class ResearcherState(TypedDict):
    """State for the research agent containing message history and metadata.

    Tracks the researcher's conversation, iteration count for limiting tool
    calls, the research topic being investigated, compressed findings, and
    raw research notes for detailed analysis.
    """

    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    tool_call_iterations: int
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]


class ResearcherOutputState(TypedDict):
    """Output state for the research agent containing final research results.

    Represents the final output of the research process with compressed
    findings and all raw notes gathered during execution.
    """

    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]


# ===== STRUCTURED OUTPUT SCHEMAS =====


class ClarifyWithUser(BaseModel):
    """Schema for user clarification decisions during scoping phase."""

    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description="A question to ask the user to clarify the report scope",
    )
    verification: str = Field(
        description="Verify message that we will start research after the user has provided the necessary information.",
    )


class ResearchQuestion(BaseModel):
    """Schema for research brief generation."""

    research_brief: str = Field(
        description="A research question that will be used to guide the research.",
    )


class Summary(BaseModel):
    """Schema for webpage content summarization."""

    summary: str = Field(description="Concise summary of the webpage content")
    key_excerpts: str = Field(
        description="Important quotes and excerpts from the content"
    )

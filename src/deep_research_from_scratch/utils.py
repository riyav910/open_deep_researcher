"""Research utilities, search tools, and citation validation helpers.

This module provides cross-platform helpers, web search tools backed by Tavily
with retry/backoff handling, content summarization, message text extraction,
and citation verification utilities.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import HumanMessage
from langchain_core.tools import InjectedToolArg, tool
from tavily import TavilyClient
from typing_extensions import Annotated, List, Literal

from deep_research_from_scratch.config import (
    ConfigurationError,
    ResearchConfig,
    get_chat_model,
)
from deep_research_from_scratch.prompts import summarize_webpage_prompt
from deep_research_from_scratch.state_research import Summary

logger = logging.getLogger(__name__)

_URL_PATTERN = re.compile(r"https?://[^\s\)\]\>,\"']+")

# Optional module-level caches for lazy initialization (monkeypatchable in tests).
summarization_model: Any = None
tavily_client: Any = None


# ===== UTILITY FUNCTIONS =====


def get_today_str() -> str:
    """Get current date in a cross-platform human-readable format."""
    now = datetime.now()
    return f"{now.strftime('%a %b')} {now.day}, {now.year}"


def get_current_dir() -> Path:
    """Get the current directory of the module.

    Compatible with both Jupyter notebooks and regular Python scripts.

    Returns:
        Path object representing the current directory.
    """
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def convert_path_for_mcp(path: Path) -> str:
    """Convert a path to Windows format for MCP servers on WSL.

    Args:
        path: Path object to convert.

    Returns:
        String path in Windows format on WSL, unchanged otherwise.
    """
    path_str = str(path)

    if platform.system() == "Linux" and "microsoft" in platform.release().lower():
        try:
            result = subprocess.run(
                ["wslpath", "-w", path_str],
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except Exception:
            logger.debug("Failed to convert WSL path %s; using original path.", path_str)
            return path_str

    return path_str


def extract_text_content(content: Any) -> str:
    """Normalize string or structured list-based LLM message content to plain text.

    Args:
        content: Message content (string, list of content blocks, dict, or object).

    Returns:
        Concatenated plain-text content string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
            elif hasattr(part, "text"):
                parts.append(str(part.text))
            elif hasattr(part, "get"):
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


def extract_urls(text: str) -> list[str]:
    """Extract unique HTTP(S) URLs from text while preserving first-seen order."""
    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_PATTERN.findall(text or ""):
        cleaned = match.rstrip(".;:")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def validate_citations(report_text: str, known_urls: Sequence[str]) -> dict[str, Any]:
    """Validate URL citations in a generated report against known research sources.

    Args:
        report_text: Final markdown report content.
        known_urls: URLs gathered during research tool execution.

    Returns:
        Dictionary containing cited_urls, verified_urls, unverified_urls,
        has_sources_section, and verification_rate.
    """
    normalized_known = {u.rstrip(".;:/") for u in known_urls if u}
    cited_urls = extract_urls(report_text)
    verified = [u for u in cited_urls if u.rstrip(".;:/") in normalized_known]
    unverified = [u for u in cited_urls if u.rstrip(".;:/") not in normalized_known]
    has_sources = bool(re.search(r"(?im)^#{1,4}\s+sources\b", report_text or ""))
    rate = len(verified) / len(cited_urls) if cited_urls else 1.0
    return {
        "cited_urls": cited_urls,
        "verified_urls": verified,
        "unverified_urls": unverified,
        "has_sources_section": has_sources,
        "verification_rate": round(rate, 4),
    }


# ===== LAZY CLIENT INITIALIZATION =====


def get_summarization_model() -> Any:
    """Return the configured summarization chat model, initializing lazily."""
    global summarization_model
    if summarization_model is None:
        cfg = ResearchConfig.from_env()
        summarization_model = get_chat_model(cfg.summarization_model)
    return summarization_model


def get_tavily_client() -> Any:
    """Return a TavilyClient instance, validating TAVILY_API_KEY lazily."""
    global tavily_client
    if tavily_client is None:
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "Missing API key: set TAVILY_API_KEY in your environment or .env file "
                "to run web search."
            )
        tavily_client = TavilyClient(api_key=api_key)
    return tavily_client


# ===== SEARCH FUNCTIONS =====


def tavily_search_multiple(
    search_queries: List[str],
    max_results: int = 3,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = True,
) -> List[dict]:
    """Perform search using Tavily API for multiple queries with retry logic.

    Args:
        search_queries: List of search queries to execute.
        max_results: Maximum number of results per query.
        topic: Topic filter for search results.
        include_raw_content: Whether to include raw webpage content.

    Returns:
        List of search result dictionaries.
    """
    client = get_tavily_client()
    cfg = ResearchConfig.from_env()
    search_docs: list[dict] = []

    for query in search_queries:
        last_error: Exception | None = None
        for attempt in range(cfg.search_max_retries + 1):
            try:
                result = client.search(
                    query,
                    max_results=max_results,
                    include_raw_content=include_raw_content,
                    topic=topic,
                )
                search_docs.append(result)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt < cfg.search_max_retries:
                    delay = cfg.search_retry_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Tavily search failed for query=%r (attempt %d/%d): %s. Retrying in %.2fs.",
                        query,
                        attempt + 1,
                        cfg.search_max_retries + 1,
                        exc,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
        if last_error is not None:
            logger.error(
                "Tavily search exhausted retries for query=%r: %s",
                query,
                last_error,
            )
            raise last_error

    return search_docs


def summarize_webpage_content(webpage_content: str) -> str:
    """Summarize webpage content using the configured summarization model.

    Args:
        webpage_content: Raw webpage content to summarize.

    Returns:
        Formatted summary with key excerpts, or truncated raw content on error.
    """
    try:
        model = get_summarization_model()
        structured_model = model.with_structured_output(Summary)
        summary = structured_model.invoke(
            [
                HumanMessage(
                    content=summarize_webpage_prompt.format(
                        webpage_content=webpage_content,
                        date=get_today_str(),
                    )
                )
            ]
        )
        return (
            f"<summary>\n{summary.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary.key_excerpts}\n</key_excerpts>"
        )
    except Exception as exc:
        logger.warning("Failed to summarize webpage content: %s", exc)
        return webpage_content[:1000] + "..." if len(webpage_content) > 1000 else webpage_content


def deduplicate_search_results(search_results: List[dict]) -> dict:
    """Deduplicate search results by URL to avoid processing duplicate content.

    Args:
        search_results: List of search result dictionaries.

    Returns:
        Dictionary mapping URLs to unique results.
    """
    unique_results: dict[str, dict] = {}
    for response in search_results:
        for result in response.get("results", []):
            url = result.get("url")
            if url and url not in unique_results:
                unique_results[url] = result
    return unique_results


def process_search_results(unique_results: dict) -> dict:
    """Process search results by summarizing raw content where available.

    Args:
        unique_results: Dictionary of unique search results.

    Returns:
        Dictionary of processed results with summaries.
    """
    summarized_results: dict[str, dict[str, str]] = {}
    for url, result in unique_results.items():
        if not result.get("raw_content"):
            content = result.get("content", "")
        else:
            content = summarize_webpage_content(result["raw_content"])

        summarized_results[url] = {
            "title": result.get("title", url),
            "content": content,
        }
    return summarized_results


def format_search_output(summarized_results: dict) -> str:
    """Format search results into a well-structured string output.

    Args:
        summarized_results: Dictionary of processed search results.

    Returns:
        Formatted string of search results with clear source separation.
    """
    if not summarized_results:
        return (
            "No valid search results found. "
            "Please try different search queries or use a different search API."
        )

    formatted_output = "Search results: \n\n"
    for i, (url, result) in enumerate(summarized_results.items(), 1):
        formatted_output += f"\n\n--- SOURCE {i}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n\n"
        formatted_output += f"SUMMARY:\n{result['content']}\n\n"
        formatted_output += "-" * 80 + "\n"
    return formatted_output


# ===== RESEARCH TOOLS =====


@tool(parse_docstring=True)
def tavily_search(
    query: str,
    max_results: Annotated[int, InjectedToolArg] = 3,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
) -> str:
    """Fetch results from Tavily search API with content summarization.

    Args:
        query: A single search query to execute
        max_results: Maximum number of results to return
        topic: Topic to filter results by ('general', 'news', 'finance')

    Returns:
        Formatted string of search results with summaries
    """
    search_results = tavily_search_multiple(
        [query],
        max_results=max_results,
        topic=topic,
        include_raw_content=True,
    )
    unique_results = deduplicate_search_results(search_results)
    summarized_results = process_search_results(unique_results)
    return format_search_output(summarized_results)


@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"

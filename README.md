<div align="center">

<img src="agent-chat-ui/public/logo.png" alt="Open Deep Researcher logo" width="220" />

# Open Deep Researcher

**An extensible, multi-agent deep research framework built with LangGraph, featuring parallel research execution, iterative supervisor orchestration, source-grounded synthesis, and citation-backed report generation.**

[![CI](https://github.com/riyav910/open-deep-researcher/actions/workflows/ci.yml/badge.svg)](https://github.com/riyav910/open-deep-researcher/actions/workflows/ci.yml)
[![Security](https://github.com/riyav910/open-deep-researcher/actions/workflows/security.yml/badge.svg)](https://github.com/riyav910/open-deep-researcher/actions/workflows/security.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LangGraph](https://img.shields.io/badge/built%20with-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Architecture](#architecture) • [Quick Start](#installation) • [Configuration](#environment-variables) • [API Docs](#graph--api-reference) • [Deployment](#deployment) • [Contributing](#contributing)

</div>

---

## Overview

Single-prompt LLM research breaks down on complex, multi-faceted questions: queries are under-scoped, context windows fill with noisy raw web pages, searches run sequentially, and final answers drop or fabricate citations.

**Open Deep Researcher** solves this by orchestrating specialized LangGraph agents with typed state, structured outputs, bounded parallelism, and explicit reflection loops (`think_tool`) — taking a query from initial clarification all the way to a structured, citation-backed Markdown report.

### Key Capabilities

- **Structured Scoping & Clarification** — Detects empty or ambiguous queries before spending search budgets, asks targeted follow-up questions, and compiles a concrete research brief (`ClarifyWithUser` / `ResearchQuestion` schemas with JSON fallback parsing).
- **Iterative Supervisor Orchestration** — Decomposes complex briefs into independent sub-topics, delegates them concurrently via `ConductResearch` (bounded by `MAX_CONCURRENT_RESEARCHERS`), reflects between rounds, and terminates cleanly on `ResearchComplete` or iteration limits.
- **Isolated Parallel Researchers** — Each sub-researcher runs in its own context window with `tavily_search` (deduplication + webpage summarization + retry/backoff) and `think_tool`, then compresses findings while filtering internal reflections.
- **Local Document Research via MCP** — Includes a standalone `research_agent_mcp` workflow powered by the Model Context Protocol filesystem server (with WSL/Windows path conversion).
- **Multi-Provider Abstraction** — Switch cleanly between **Google Gemini** (default), **OpenAI**, and **Anthropic** per role via environment variables (`config.py`), with lazy client initialization, retry counts, and request timeouts.
- **Failure Isolation & Citation Checks** — Sub-researcher failures are isolated with `asyncio.gather(..., return_exceptions=True)` so sibling research completes; generated reports are checked against collected URLs via `validate_citations`.
- **Full-Stack Ready** — Ships with LangGraph Studio compatibility, a Next.js **Agent Chat UI** (`agent-chat-ui/`), Docker Compose deployment, and five step-by-step tutorial notebooks (`Notebooks/`).

---

## Architecture

The full end-to-end graph (`research_agent_full`) connects scoping, supervised parallel research, and report synthesis:

```mermaid
flowchart TD
    START([Start]) --> Q[User Query]
    Q --> C["clarify_with_user\n(Structured Clarification)"]
    C -- "Empty / needs clarification" --> END1([End: Return Question])
    C -- "Clear scope" --> B["write_research_brief\n(ResearchQuestion Schema)"]
    B --> S["supervisor\n(Plan & Decompose Brief)"]

    subgraph SUP["supervisor_subgraph (Iterative Orchestration)"]
        direction TB
        S --> ST["supervisor_tools\n(Enforce Iteration Limit & Concurrency Cap)"]
        ST -- "think_tool" --> S
        ST -- "ConductResearch (parallel, max 3)" --> R1["Researcher 1\n(tavily_search + think_tool + compress)"]
        ST -- "ConductResearch (parallel, max 3)" --> R2["Researcher 2\n(tavily_search + think_tool + compress)"]
        ST -- "ConductResearch (parallel, max 3)" --> R3["Researcher 3\n(tavily_search + think_tool + compress)"]
        R1 --> ST
        R2 --> ST
        R3 --> ST
    end

    ST -- "ResearchComplete / max iterations / no tool calls" --> F["final_report_generation\n(Synthesize Markdown + Citation Check)"]
    F --> END2([End: Final Report])

    MCP["Standalone: research_agent_mcp\n(Local Files via MCP Filesystem Server)"]
```

For a detailed module-by-module walkthrough, see [README_WORKFLOW.md](README_WORKFLOW.md).

---

## Demo & Screenshots

> UI screenshots and a short demo GIF of `agent-chat-ui` and LangGraph Studio are tracked on the [Roadmap](ROADMAP.md). To run the interactive UI locally right away, follow the [Docker Setup](#docker-compose-recommended-for-full-stack) below.

---

## Installation

### Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** package manager
- A **Tavily API key** ([tavily.com](https://tavily.com))
- At least one LLM provider API key: **Google Gemini** (default, [aistudio.google.com](https://aistudio.google.com/app/apikey)), **OpenAI**, or **Anthropic**
- **Node.js** (optional, required only for `research_agent_mcp` and local `agent-chat-ui` development)

### Windows (PowerShell)

```powershell
git clone https://github.com/riyav910/open-deep-researcher.git
cd open-deep-researcher
uv sync --extra dev
Copy-Item .env.example .env
# Edit .env and add TAVILY_API_KEY and GOOGLE_API_KEY (or another provider key)
uv run langgraph dev --allow-blocking
```

### Linux & macOS

```bash
git clone https://github.com/riyav910/open-deep-researcher.git
cd open-deep-researcher
uv sync --extra dev
cp .env.example .env
# Edit .env and add TAVILY_API_KEY and GOOGLE_API_KEY (or another provider key)
uv run langgraph dev --allow-blocking
```

Once started, open LangGraph Studio at:
`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

### Running Tests & Checks (No API Keys Required)

All unit and integration tests use deterministic mocked LLM and search responses:

```bash
uv run ruff check src/ tests/
uv run mypy src/deep_research_from_scratch
uv run pytest
```

---

## Environment Variables

Copy `.env.example` to `.env` and configure the variables you need.

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `TAVILY_API_KEY` | Yes (web search) | — | Tavily Search API key used by `tavily_search`. |
| `GOOGLE_API_KEY` | Yes (if `google_genai`) | — | Google Gemini API key (default provider). |
| `OPENAI_API_KEY` | If using `openai` | — | OpenAI API key. |
| `ANTHROPIC_API_KEY` | If using `anthropic` | — | Anthropic API key. |
| `LANGSMITH_API_KEY` | Optional | — | Enables LangSmith tracing and observability. |
| `LLM_PROVIDER` | Optional | `google_genai` | Default provider: `google_genai`, `openai`, or `anthropic`. |
| `LLM_MODEL` | Optional | Provider default | Default model name (e.g., `gemini-3.1-flash-lite`, `gpt-4.1`). |
| `RESEARCH_MODEL` | Optional | `LLM_MODEL` | Model override for sub-researchers (`provider:model` supported). |
| `SUPERVISOR_MODEL` | Optional | `LLM_MODEL` | Model override for the supervisor agent. |
| `WRITER_MODEL` | Optional | `LLM_MODEL` | Model override for final report synthesis. |
| `SUMMARIZATION_MODEL` | Optional | `LLM_MODEL` | Model override for webpage summarization. |
| `COMPRESS_MODEL` | Optional | `LLM_MODEL` | Model override for research compression. |
| `LLM_TEMPERATURE` | Optional | `0.0` | Sampling temperature for initialized chat models. |
| `LLM_MAX_TOKENS` | Optional | `32000` | Max output tokens for compression and report writing. |
| `LLM_MAX_RETRIES` | Optional | `3` | Retry count passed to chat model clients. |
| `LLM_TIMEOUT_SECONDS` | Optional | `60.0` | Per-request timeout in seconds for LLM calls. |
| `MAX_RESEARCHER_ITERATIONS` | Optional | `6` | Hard cap on supervisor planning/delegation iterations. |
| `MAX_CONCURRENT_RESEARCHERS` | Optional | `3` | Max parallel researcher subgraphs executed concurrently. |
| `SEARCH_MAX_RESULTS` | Optional | `3` | Default Tavily results per query. |
| `SEARCH_MAX_RETRIES` | Optional | `2` | Retries on transient Tavily search errors. |
| `SEARCH_RETRY_BACKOFF_SECONDS` | Optional | `1.0` | Base exponential backoff delay between search retries. |

---

## Example Research Queries

- *"Compare SQLite, Redis, and PostgreSQL as LangGraph checkpoint backends for production multi-agent apps, covering latency, durability, and operational cost."*
- *"Analyze the state of open-weights coding LLMs in 2026 across benchmark performance, context lengths, licensing, and local hardware requirements."*
- *"Summarize the key architectural differences between REST, GraphQL, and MCP for exposing enterprise tools to AI agents, citing official specifications."*

### Sample Output Format

```markdown
# Comparing SQLite, Redis, and PostgreSQL for LangGraph Checkpointing

## Executive Summary
Each backend targets a distinct deployment tier: SQLite suits single-node prototypes,
Redis optimizes low-latency ephemeral state, and PostgreSQL provides transactional
durability for distributed multi-worker deployments [1][2].

## Architecture Comparison
...

### Sources
[1] LangGraph Persistence Documentation: https://langchain-ai.github.io/langgraph/concepts/persistence/
[2] PostgreSQL Documentation: https://www.postgresql.org/docs/
```

---

## Graph & API Reference

### Exposed Graphs (`langgraph.json`)

| Graph ID | Entry Point | Purpose |
| --- | --- | --- |
| `scope_research` | `research_agent_scope.py:scope_research` | Clarification and structured research brief generation |
| `research_agent` | `research_agent.py:researcher_agent` | Single iterative web researcher with reflection and compression |
| `research_agent_mcp` | `research_agent_mcp.py:agent_mcp` | Local document researcher powered by MCP filesystem tools |
| `research_agent_supervisor` | `multi_agent_supervisor.py:supervisor_agent` | Supervisor orchestrating parallel researchers |
| `research_agent_full` | `research_agent_full.py:agent` | End-to-end scoping, research, and report generation pipeline |

### Embedding in Python (with Optional Checkpointing)

Use `build_full_graph(checkpointer=...)` to embed the workflow in your own application and resume interrupted research threads:

```python
import asyncio
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from deep_research_from_scratch.research_agent_full import build_full_graph

async def main() -> None:
    graph = build_full_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "session-1"}}
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Compare Rust and Go for CLI tools.")]},
        config=config,
    )
    print(result.get("final_report") or result["messages"][-1].content)

asyncio.run(main())
```

### LangGraph Server Endpoints

When running `uv run langgraph dev --allow-blocking` (port `2024`) or Docker Compose (proxy on port `3024`), interactive OpenAPI docs are available at `/docs`:

- `GET /ok` — Server health check
- `POST /threads` — Create a persistent research thread
- `POST /threads/{thread_id}/runs/stream` — Stream graph execution events (`assistant_id: "research_agent_full"`)
- `GET /threads/{thread_id}/state` — Inspect the current workflow state and generated report

---

## Deployment

### Docker Compose (Recommended for Full Stack)

Starts the LangGraph API server, Nginx reverse proxy, and Next.js Agent Chat UI with persistent checkpoint storage.

1. Copy `.env.example` to `.env` and populate your API keys.
2. Create the external Docker volume (one-time setup):
   ```bash
   docker volume create langgraph-checkpoints
   ```
3. Build and start all services:
   ```bash
   docker compose up --build
   ```
4. Access the services:
   - **Agent Chat UI:** `http://127.0.0.1:3001`
   - **Backend API Docs:** `http://127.0.0.1:3024/docs`
   - **LangGraph Studio:** `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`
5. Stop the stack:
   ```bash
   docker compose down
   ```

> **Note:** After modifying `pyproject.toml` dependencies, run `uv lock` locally before building the Docker image because `Dockerfile` uses `uv sync --locked --group dev`.

---

## Project Structure

```text
open-deep-researcher/
├── .github/
│   ├── ISSUE_TEMPLATE/          # Bug report and feature request templates
│   ├── workflows/               # CI (ci.yml) and security scans (security.yml)
│   └── PULL_REQUEST_TEMPLATE.md
├── agent-chat-ui/               # Next.js web interface for streaming research
├── docker/                      # Nginx reverse proxy configuration
├── Notebooks/                   # Five progressive LangGraph tutorial notebooks
├── src/deep_research_from_scratch/
│   ├── config.py                # Env config, multi-provider factory, token tracking
│   ├── prompts.py               # Scoping, research, supervisor, and writer prompts
│   ├── research_agent_scope.py  # Clarification and brief generation graph
│   ├── research_agent.py        # Single web researcher graph
│   ├── research_agent_mcp.py    # Local filesystem researcher (MCP) graph
│   ├── multi_agent_supervisor.py# Parallel supervisor orchestration graph
│   ├── research_agent_full.py   # End-to-end full pipeline + build_full_graph()
│   ├── state_*.py               # Typed state definitions and Pydantic schemas
│   └── utils.py                 # Tavily search, retries, content & citation helpers
├── tests/
│   ├── unit/                    # Deterministic unit tests for each component
│   ├── integration/             # End-to-end routing and workflow tests
│   └── conftest.py              # Shared mocked LLM fixtures and cache isolation
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── ROADMAP.md
├── SECURITY.md
├── compose.yaml
├── Dockerfile
├── langgraph.json
└── pyproject.toml
```

---

## Roadmap

See [ROADMAP.md](ROADMAP.md) for current milestones toward `v1.0.0`, including automated evaluation harnesses, pluggable search backends, persistent checkpointing guides, and UI streaming improvements.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before submitting a pull request. For security disclosures, see [SECURITY.md](SECURITY.md).

## Acknowledgements

This project builds on the multi-agent deep research architecture patterns popularized by LangChain/LangGraph and began as an internship exploration project during Infosys Springboard. It is maintained independently and is not affiliated with or endorsed by any organization.

## License

MIT License — see [LICENSE](LICENSE) for details.

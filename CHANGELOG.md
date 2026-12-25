# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Centralized configuration and multi-provider LLM factory (`src/deep_research_from_scratch/config.py`) supporting Google Gemini, OpenAI, and Anthropic with retry/timeout controls and `TokenUsageTracker`.
- Lazy client/model initialization across all agent modules so imports and offline tests work without live API keys.
- Citation extraction and verification helpers (`extract_urls`, `validate_citations`) and shared `extract_text_content` utility in `utils.py`.
- `build_full_graph(checkpointer=...)` helper in `research_agent_full.py` for optional LangGraph checkpointing when embedding the framework.
- Unit and integration test suite under `tests/` with fully mocked LLM and search responses.
- GitHub Actions workflows for CI (`.github/workflows/ci.yml`) and security auditing (`.github/workflows/security.yml`).
- Open-source governance files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `ROADMAP.md`, issue templates, PR template).
- Rebuilt `README.md` with architecture diagram, cross-platform installation, environment variable reference, API docs, and deployment guide.

### Changed
- Replaced bare `print()` calls with structured `logging` across agent and utility modules.
- Supervisor enforces `max_concurrent_researchers` using `asyncio.Semaphore` and isolates sub-researcher failures with `asyncio.gather(..., return_exceptions=True)`.
- `get_notes_from_tool_calls` excludes internal `think_tool` reflections from final report notes.
- Updated `.env.example` with optional provider, model, retry, timeout, and concurrency settings.

### Fixed
- Fixed syntax error (stray character on line 1) in `src/deep_research_from_scratch/research_agent_full.py`.
- Fixed Windows compatibility crash in `get_today_str()` caused by POSIX-only `%-d` format specifier.
- Fixed missing `.format(date=...)` and `.format(research_topic=...)` calls in `research_agent.py` and `research_agent_mcp.py`.
- Removed raw traceback leakage from user-facing clarification fallback messages in `research_agent_scope.py`.
- Added deterministic empty/whitespace query handling before calling the scoping LLM.
- Added exponential backoff retry handling for transient Tavily search failures and defensive handling for unknown/failing tools.

## [0.1.0] - 2025-12-26

### Added
- Initial multi-agent deep research implementation with five runnable LangGraph workflows (`scope_research`, `research_agent`, `research_agent_mcp`, `research_agent_supervisor`, `research_agent_full`).
- Interactive tutorial notebooks (`Notebooks/1_scoping.ipynb` through `Notebooks/5_full_agent.ipynb`).
- Next.js Agent Chat UI (`agent-chat-ui/`) and Docker Compose setup (`compose.yaml`, `Dockerfile`, `docker/nginx.conf`).

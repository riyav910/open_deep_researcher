# Roadmap

This roadmap tracks planned milestones for **Open Deep Researcher** on the path to a stable `v1.0.0` release.

> Priorities evolve based on genuine community feedback and real-world usage. Open a [Feature Request](.github/ISSUE_TEMPLATE/feature_request.yml) to propose or upvote items.

## Near-Term (v0.2.x — Reliability & Developer Experience)

- [x] Centralized multi-provider configuration (`google_genai`, `openai`, `anthropic`) with retry and timeout settings
- [x] Offline unit and integration test suite with mocked LLM and search responses
- [x] GitHub Actions CI (Ruff, mypy, pytest, config validation) and security auditing (`pip-audit`, Bandit)
- [x] Repository governance files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, templates)
- [ ] Add automated evaluation harness measuring citation precision/recall and research brief quality
- [ ] Expose token usage and per-node latency summaries cleanly in graph state and UI
- [ ] Add pluggable search backend interface (Tavily default + DuckDuckGo/Exa/Brave adapters)
- [ ] Publish live UI screenshots and demo GIF in `README.md`

## Mid-Term (v0.3.x — Production Readiness)

- [ ] Persistent SQLite / Postgres checkpointing guide and Docker integration example
- [ ] Optional claim-level citation verification pass before finalizing reports
- [ ] Streaming progress events for sub-agent delegations in `agent-chat-ui`
- [ ] Expand MCP integration examples (database, docs, and custom internal tools)
- [ ] Sync tutorial notebooks with the updated `config.py` provider abstraction

## Target: v1.0.0 (Stable Release)

- [ ] Stable Python package API and documented breaking-change policy
- [ ] Complete API reference and deployment guides (Docker, Cloud Run / Fly.io / LangGraph Platform)
- [ ] Verified compatibility matrix across Gemini, OpenAI, and Anthropic models
- [ ] Battle-tested from external contributor feedback and real-world deployments

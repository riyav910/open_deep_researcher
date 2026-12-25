# Contributing to Open Deep Researcher

Thank you for your interest in contributing! Whether you're reporting a bug, improving documentation, adding tests, or extending the multi-agent workflow, your contributions are welcome.

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/<your-username>/open_deep_researcher.git
   cd open_deep_researcher
   ```
2. Install dependencies (including dev tools for linting, type checking, and testing) using [uv](https://docs.astral.sh/uv/getting-started/installation/):
   ```bash
   uv sync --extra dev
   ```
3. Copy `.env.example` to `.env` if you plan to run live graphs against an LLM provider and Tavily search. Unit and integration tests run fully offline with mocked responses and require **no** API keys.

## Running Checks Locally

Run the same checks enforced by CI before opening a pull request:

```bash
uv run ruff check src/ tests/
uv run mypy src/deep_research_from_scratch
uv run pytest
```

## Making Changes

1. Create a descriptive branch from `main`:
   ```bash
   git checkout -b fix/handle-empty-search-results
   ```
2. Keep pull requests focused on a single concern.
3. Follow Google-style docstrings for public functions/classes and avoid bare `print()` statements in `src/` (use `logging.getLogger(__name__)`).
4. Add or update deterministic mocked tests in `tests/unit/` or `tests/integration/` for any behavioral change.
5. Never commit `.env` files, API keys, or unredacted logs.

### Note on Notebooks and `src/`

The `Notebooks/` directory contains the original interactive tutorials (`1_scoping.ipynb` through `5_full_agent.ipynb`). Active framework development takes place in `src/deep_research_from_scratch/`. When adding tutorial-facing changes, please note in your PR whether the corresponding notebook needs updating.

## Commit & Pull Request Guidelines

- Use clear commit messages (Conventional Commits such as `feat:`, `fix:`, `docs:`, `test:`, `refactor:` are encouraged).
- Complete the PR template checklist and link any related issue.
- Be responsive to review feedback. Maintainers aim to review PRs promptly and constructively.

## Issue Labels

- `good first issue` — Small, well-scoped tasks ideal for new contributors.
- `bug` — Reproducible defects in the framework, UI, or Docker setup.
- `enhancement` — New features, provider integrations, or performance improvements.
- `documentation` — Guides, architecture diagrams, examples, and tutorials.

## Reporting Security Issues

Please **do not** open a public issue for security vulnerabilities. See [SECURITY.md](SECURITY.md).

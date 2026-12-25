# Security Policy

## Supported Versions

Open Deep Researcher is currently in active pre-1.0 development. Security fixes are applied to the latest commit on the `main` branch.

| Version | Supported |
| ------- | --------- |
| `main`  | Yes       |
| `< 0.1` | No        |

## Reporting a Vulnerability

If you discover a security vulnerability (for example: secret leakage, unsafe MCP path traversal, dependency CVEs, or command injection), **please do not report it through a public GitHub issue**.

Instead:

1. Open a private report using GitHub's **Security Advisories** tab (`Security` → `Report a vulnerability`) if enabled on the repository.
2. Include:
   - Affected component/file and commit SHA.
   - Steps or proof-of-concept to reproduce the issue.
   - Potential impact and suggested remediation, if known.

Maintainers will acknowledge valid reports as promptly as possible, coordinate a fix, and credit reporters who wish to be acknowledged once the fix is published.

## Security Practices

- API keys and credentials are loaded from environment variables (`.env` is gitignored).
- Automated dependency auditing (`pip-audit`) and static analysis (`bandit`) run in GitHub Actions via `.github/workflows/security.yml`.
- MCP filesystem access is restricted to the configured directory (`src/deep_research_from_scratch/files` by default). Avoid pointing MCP servers at sensitive system directories.
- Error fallbacks do not expose internal Python tracebacks to end users.

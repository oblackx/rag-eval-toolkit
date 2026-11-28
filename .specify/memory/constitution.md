# rag-eval-toolkit Constitution

## Core Principles

### I. Evaluation-First Design
Every feature must be measurable through automated evaluation. All retrievers, metrics, and reporters ship with unit tests and integration tests. No feature is "done" until it has: retrieval metrics (Recall@K, MRR, NDCG), generation metrics (Faithfulness, Answer Relevance), and system metrics (latency p50/p95/p99, throughput).

### II. Plugin Architecture
Retrievers, embedding providers, rerankers, LLM providers, and reporters are implemented as plugins via registries. New implementations register themselves without modifying core code. This enables: swapping dense/sparse/hybrid/reranked retrievers, adding new embedding models (sentence_transformers, Ollama, OpenAI), and extending reporters (JSON, HTML, Markdown, CI).

### III. Test-First (NON-NEGOTIABLE)
TDD mandatory: Tests written → User approved → Tests fail → Then implement. Red-Green-Refactor cycle strictly enforced. Unit tests target ≥80% coverage for core modules. Integration tests use Testcontainers for PostgreSQL/pgvector. All tests must pass in CI before merge.

### IV. Configuration Over Code
All behavior controlled via Pydantic Settings with priority: CLI args > environment variables > .env file > defaults. No hardcoded values in retrievers, metrics, or runners. Configuration schema validated at startup. All settings documented in .env.example.

### V. Observability & Cost Tracking
Structured JSON logging required. OpenTelemetry metrics exported by default. Every evaluation run tracks: token costs, latency percentiles, throughput, and retrieval quality. Cost estimates shown before expensive LLM operations.

### VI. Security by Default
Bandit security scan on every CI run. SQL identifier validation prevents injection. HuggingFace model revisions pinned. Dependencies audited with pip-audit. Docker images scanned with Trivy. No secrets in code or logs.

## Architecture Constraints

- **Python ≥3.11** with strict type hints (mypy strict mode)
- **Async-first** for I/O (asyncpg, httpx, async retrievers)
- **No global state** — dependency injection via constructors
- **Dataclasses/Pydantic** for all data models
- **Rich** for CLI output, **Typer** for commands

## Development Workflow

1. **Specify** — Write spec using `/speckit-specify` for new features
2. **Plan** — Create implementation plan with `/speckit-plan`
3. **Tasks** — Generate actionable tasks with `/speckit-tasks`
4. **Implement** — Execute with `/speckit-implement` following TDD
5. **Converge** — Review with `/speckit-converge` until `Converged`
6. **CI** — All checks pass (ruff, mypy, unit tests 80%, integration tests, Docker build, Trivy, pip-audit)

## Quality Gates

- `ruff check .` — zero lint errors
- `ruff format --check .` — consistent formatting
- `mypy src/` — strict type checking passes
- `pytest tests/unit -v --cov=rag_eval --cov-fail-under=80` — unit tests ≥80%
- `pytest tests/integration -v` — integration tests pass (requires PostgreSQL)
- `docker build` — multi-stage build succeeds
- `bandit -r src/` — zero security findings
- `pip-audit` — no vulnerable dependencies

## Governance

Constitution supersedes all other practices. Amendments require: documentation in CHANGELOG.md, approval via PR review, migration plan for breaking changes. All PRs must verify compliance. Complexity must be justified — prefer simpler solutions (YAGNI).

**Version**: 1.0.0 | **Ratified**: 2026-11-28 | **Last Amended**: 2026-11-28
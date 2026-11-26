# RAG Eval Toolkit — 30-Day Daily Commit Plan

**Goal:** Build a production-grade RAG evaluation & benchmarking toolkit from scaffold to release in ~30 days, with one meaningful commit per day.

---

## Relevant Skills for This Project

| Skill | Category | How It Helps rag-eval-toolkit |
|-------|----------|-------------------------------|
| **code-review** | Quality/Security | Review each day's commit for correctness bugs, reuse/simplification, efficiency; run at `medium` effort before committing |
| **simplify** | Quality | After each feature, run simplification pass for reuse, altitude, efficiency cleanups |
| **security-review** | Security | Day 27 hardening + ad-hoc: scan for secrets, SQL injection, dependency vulns (Trivy/pip-audit in CI) |
| **fewer-permission-prompts** | Productivity | Scan transcripts for common read-only calls; add to project `.claude/settings.json` allowlist |
| **deep-work** | Productivity | Plan each day as a deep-work session: classify task deep vs shallow, time-block 4h focus, batch shallow work |
| **capture** | Productivity | Brain-dump design decisions, TODOs, ideas during dev; auto-classify into projects/tasks/connections |
| **reflect** | Productivity | Mid-week sanity check: reassess direction, assumptions, bias across 5 dimensions (goal, scope, quality, risk, velocity) |
| **session-handoff** | Productivity | End each day: write handoff with goal, state, decisions, next steps, skills to reload; auto-load next session |
| **weekly-review** | Productivity | End of each week (Days 7, 14, 21, 28): GET CLEAR → GET CURRENT → GET CREATIVE; score commitment health 0–100 |
| **roast** | Quality | Pressure-test major design choices (retriever architecture, metrics, CLI UX) via 5-angle panel → GO/RESHAPE/KILL |
| **fable-goal** | Productivity | Turn fuzzy implementation ideas into checked goal prompts before coding (`goal_prompt_self_check.py`) |
| **dataviz** | Quality/Docs | Day 16 HTML reporter: use design-system-agnostic palette, form heuristic, color formula, mark specs, interaction rules |
| **artifact-design** | Quality/Docs | Day 16 HTML reporter & Day 26 README diagrams: load before writing artifacts; validate with `html_validator.py` |
| **artifact-diagramming** | Docs | Day 26 architecture diagram: inline-SVG mechanics, legible in both themes, show real mechanism |
| **landing** | Docs | Not directly applicable (for landing pages), but pattern applies to project README/portfolio presentation |
| **claude-api** | Reference | Reference for model IDs, pricing, params, streaming, tool use, MCP, agents, caching, token counting |
| **workflow-authoring** | Reference | If building multi-agent eval workflows (e.g., LLM-as-judge pipeline), load before authoring Workflow scripts |

> **Note:** `code-review`, `simplify`, `security-review`, `fewer-permission-prompts`, `dataviz`, `artifact-design`, `artifact-diagramming`, `update-config`, `keybindings-help`, `workflow-authoring`, `run`, `plugin-authoring`, `init`, `claude-api` are built-in/available skills. `capture`, `deep-work`, `reflect`, `session-handoff`, `weekly-review`, `roast`, `fable-goal` are installed in `~/.claude/skills/`.

---

## Week 1: Foundation (Days 1–7)

| Day | Focus | Deliverable | Skill Checks / Hooks |
|-----|-------|-------------|----------------------|
| 1 | **Project scaffold** | `pyproject.toml`, `src/rag_eval/` package structure, CLI entry point, `README.md`, `DAILY_PLAN.md`, `.env.example`, `.gitignore`, `LICENSE` | ✅ **Done** (commit `0a0945d`/`6d35425`) |
| 2 | **Configuration system** | `config/settings.py` with Pydantic Settings: Database, Embedding, Reranker, LLM, Retrieval, Evaluation, Observability, Output | `fable-goal` → write goal prompt for config; `capture` → dump design decisions; `deep-work` → 4h focus block |
| 3 | **Dataset core** | `core/dataset.py`: `DatasetSample`, `Dataset`, loaders for JSONL/CSV/HuggingFace with format detection | `fable-goal` → goal prompt; `capture` → dataset design notes |
| 4 | **Retriever interface** | `core/retriever.py`: `BaseRetriever` ABC, `RetrievedDoc`/`RetrievalResult` dataclasses, `RetrieverRegistry` plugin pattern | `roast` → pressure-test plugin pattern; `reflect` → check abstraction level |
| 5 | **Dense retriever** | `retrievers/dense.py`: `DenseRetriever` with `EmbeddingClient` (sentence_transformers/Ollama/OpenAI), pgvector HNSW search via asyncpg | `code-review` (medium) → correctness; `simplify` → cleanup |
| 6 | **Sparse retriever** | `retrievers/sparse.py`: `SparseRetriever` using PostgreSQL `tsvector`/`tsquery` with `ts_rank_cd` for BM25 | `code-review` (medium); `security-review` → SQL injection check |
| 7 | **Hybrid retriever** | `retrievers/hybrid.py`: `HybridRetriever` combining sub-retrievers via RRF (`reciprocal_rank_fusion` function) | **Weekly Review** (Day 7): `weekly-review` → GET CLEAR/CURRENT/CREATIVE; `session-handoff` → end-of-week handoff |

---

## Week 2: Metrics, Reranking & Runner (Days 8–14)

| Day | Focus | Deliverable | Skill Checks / Hooks |
|-----|-------|-------------|----------------------|
| 8 | **Retrieval metrics** | `core/metrics.py`: `dcg_at_k`, `ndcg_at_k`, `reciprocal_rank`, `average_precision`, `compute_retrieval_metrics` (Recall@K, Precision@K, MRR, NDCG@K, MAP) | `fable-goal` → metrics spec; `code-review` (medium) → math correctness |
| 9 | **Generation metrics** | `core/metrics.py`: Faithfulness, Answer Relevance, Context Precision/Recall (LLM-as-judge stubs) | `security-review` → prompt injection in LLM judge; `capture` → judge prompt designs |
| 10 | **System metrics** | `core/metrics.py`: Latency percentiles (p50/p95/p99), throughput, token cost tracking | `simplify` → avoid duplicate percentile logic; `deep-work` → focused implementation |
| 11 | **Reranked retriever** | `retrievers/reranked.py`: `RerankedRetriever` wrapping base retriever with `CrossEncoderClient` (sentence_transformers/Ollama) | `roast` → wrapper vs composition decision; `reflect` → API consistency |
| 12 | **Evaluation runner** | `core/runner.py`: `EvaluationRunner` with semaphore concurrency, `run_evaluation`, `run_comparison` | `code-review` (high) → concurrency bugs; `security-review` → resource exhaustion |
| 13 | **CLI commands** | `cli.py`: `eval run`, `eval compare`, `eval ci`, `eval baseline`, `config init/show/set-db` | `fable-goal` → CLI UX spec; `capture` → command hierarchy |
| 14 | **Unit tests** | `tests/unit/test_metrics.py`: 80%+ coverage for metrics module | **Weekly Review** (Day 14): `weekly-review`; `code-review` (low) → test quality; `session-handoff` |

---

## Week 3: Reporters, Docker & CI (Days 15–21)

| Day | Focus | Deliverable | Skill Checks / Hooks |
|-----|-------|-------------|----------------------|
| 15 | **JSON reporter** | `reporters/json.py`: `JSONReporter` with structured output | `simplify` → minimize output schema; `code-review` (low) |
| 16 | **HTML reporter** | `reporters/html.py`: `HTMLReporter` with Jinja2 template + Chart.js visualizations | **`dataviz`** (load first!) → palette, form heuristic, color formula, mark specs; **`artifact-design`** → validate with `html_validator.py`; `artifact-diagramming` → inline SVG charts |
| 17 | **Markdown reporter** | `reporters/markdown.py`: `MarkdownReporter` for GitHub-friendly output | `simplify` → table formatting; `code-review` (low) |
| 18 | **CI reporter** | `reporters/ci.py`: `CIReporter` with threshold checks, GitHub Actions annotations (`::error`), exit code 1 on regression | `security-review` → threshold config injection; `code-review` (medium) |
| 19 | **Docker** | `Dockerfile` (multi-stage), `docker-compose.yml` (postgres+pgvector, app, ollama), `.dockerignore` | `security-review` → non-root user, slim base, secret handling; `code-review` (low) |
| 20 | **GitHub Actions CI** | `.github/workflows/ci.yml`: lint, typecheck, unit tests (80%), integration tests (Testcontainers), Docker build, Trivy, pip-audit | **`fewer-permission-prompts`** → scan transcripts for allowlist; `security-review` → supply chain (Trivy, pip-audit); `code-review` (medium) |
| 21 | **Database init** | `scripts/init_db.sql`: pgvector extension, documents table, HNSW index, tsvector+GIN, evaluation_runs, query_results | **Weekly Review** (Day 21): `weekly-review`; `session-handoff`; `reflect` → schema evolution path |

---

## Week 4: Benchmarks, Docs, Polish & Release (Days 22–30)

| Day | Focus | Deliverable | Skill Checks / Hooks |
|-----|-------|-------------|----------------------|
| 22 | **Benchmark script** | `scripts/benchmark.py`: Automated eval across HotpotQA, SQuAD, MS MARCO with baseline save/compare | `fable-goal` → benchmark spec; `capture` → dataset prep notes; `deep-work` |
| 23 | **Integration tests** | `tests/integration/`: Testcontainers PostgreSQL tests for dense/sparse/hybrid retrievers | `code-review` (high) → test isolation, flakiness; `security-review` → test DB cleanup |
| 24 | **Documentation** | `docs/`: MkDocs with API reference, quickstart, configuration, CLI, retrievers, metrics, reporters | `artifact-design` → MkDocs structure; `artifact-diagramming` → API flow diagrams |
| 25 | **Example configs** | `configs/`: `.env.example`, retriever configs, dataset samples | `capture` → config rationale; `simplify` → reduce boilerplate |
| 26 | **README polish** | Complete `README.md`: architecture diagram, quickstart, metrics table, retriever comparison, project structure | **`artifact-diagramming`** → architecture SVG; **`dataviz`** → metrics comparison chart; **`artifact-design`** → validate; `landing` pattern → hero + quickstart |
| 27 | **Security hardening** | Address Bandit findings: HuggingFace revision pin, SQL identifier validation, dependency updates | **`security-review`** (max effort) → full audit; `code-review` (security focus); Trivy/pip-audit in CI |
| 28 | **Release prep** | `CHANGELOG.md`, version bump, GitHub Release draft, PyPI publish config | **Weekly Review** (Day 28): `weekly-review`; `session-handoff`; `reflect` → release readiness |
| 29 | **Final testing** | Full CI pass, docker-compose up, benchmark run, regression test | `code-review` (low) → smoke test; `roast` → final pressure test of release candidate |
| 30 | **Release v0.1.0** | Tag `v0.1.0`, publish to PyPI, announce on GitHub/LinkedIn/X | `session-handoff` → post-release handoff; `capture` → lessons learned; announce via `li-post`/`x-post` skills |

---

## Commit Message Convention

All commits follow **Conventional Commits**:

```
<type>(<scope>): <subject>

<body>

<footer>
```

Types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `ci`, `perf`, `security`

Examples:
- `feat(config): add Pydantic Settings with nested models`
- `fix(retrievers/dense): add revision pin to HuggingFace downloads`
- `docs: add architecture diagram to README`

---

## Quality Gates (Every Commit)

- [ ] `ruff check .` passes
- [ ] `mypy src/` passes
- [ ] `pytest tests/unit -v` passes
- [ ] **`code-review` at `medium` effort** (or `high` for runner/concurrency/security-critical code)
- [ ] **`simplify` pass** after feature complete
- [ ] **`security-review`** for Days 6, 9, 12, 18, 19, 20, 27
- [ ] No `Co-Authored-By` trailers
- [ ] Author: `Mohammed Amine ELBOUHALI <amineelbouhali6@gmail.com>`

---

## Weekly Cadence (Automated via Skills)

| Week | End Day | Skill | Purpose |
|------|---------|-------|---------|
| 1 | Day 7 | `weekly-review` + `session-handoff` | Inventory open loops, gate checklist, score commitment health 0–100 |
| 2 | Day 14 | `weekly-review` + `session-handoff` | Same + review metrics module test coverage |
| 3 | Day 21 | `weekly-review` + `session-handoff` | Same + CI/Docker readiness |
| 4 | Day 28 | `weekly-review` + `session-handoff` | Same + release readiness; `reflect` for go/no-go |

---

## Skill Loading Quick Reference

```bash
# Before each day's work:
/skill deep-work        # Plan 4h focus block, batch shallow work
/skill fable-goal       # Turn today's focus into checked goal prompt
/skill capture          # Dump any design decisions, TODOs during dev

# After feature complete (before commit):
/skill code-review      # medium (high for runner/security days)
/skill simplify         # Reuse, altitude, efficiency
/skill security-review  # On security-critical days (see table)

# End of day:
/skill session-handoff  # Write handoff, auto-load next session

# End of week (Days 7, 14, 21, 28):
/skill weekly-review    # GET CLEAR → GET CURRENT → GET CREATIVE

# For major design decisions:
/skill roast            # 5-angle panel → GO/RESHAPE/KILL
/skill reflect          # Sanity check across 5 dimensions

# For reporters/docs (Days 16, 24, 26):
/skill dataviz          # Load BEFORE writing charts/visualizations
/skill artifact-design  # Load BEFORE writing HTML/Markdown artifacts
/skill artifact-diagramming  # For architecture diagrams
```
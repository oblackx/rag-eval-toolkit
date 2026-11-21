# RAG Eval Toolkit — 30-Day Daily Commit Plan

**Goal:** Build a production-grade RAG evaluation & benchmarking toolkit from scaffold to release in ~30 days, with one meaningful commit per day.

---

## Week 1: Foundation (Days 1–7)

| Day | Focus | Deliverable |
|-----|-------|-------------|
| 1 | **Project scaffold** | `pyproject.toml`, `src/rag_eval/` package structure, CLI entry point, `README.md`, `DAILY_PLAN.md`, `.env.example`, `.gitignore`, `LICENSE` |
| 2 | **Configuration system** | `config/settings.py` with Pydantic Settings: Database, Embedding, Reranker, LLM, Retrieval, Evaluation, Observability, Output |
| 3 | **Dataset core** | `core/dataset.py`: `DatasetSample`, `Dataset`, loaders for JSONL/CSV/HuggingFace with format detection |
| 4 | **Retriever interface** | `core/retriever.py`: `BaseRetriever` ABC, `RetrievedDoc`/`RetrievalResult` dataclasses, `RetrieverRegistry` plugin pattern |
| 5 | **Dense retriever** | `retrievers/dense.py`: `DenseRetriever` with `EmbeddingClient` (sentence_transformers/Ollama/OpenAI), pgvector HNSW search via asyncpg |
| 6 | **Sparse retriever** | `retrievers/sparse.py`: `SparseRetriever` using PostgreSQL `tsvector`/`tsquery` with `ts_rank_cd` for BM25 |
| 7 | **Hybrid retriever** | `retrievers/hybrid.py`: `HybridRetriever` combining sub-retrievers via RRF (`reciprocal_rank_fusion` function) |

---

## Week 2: Metrics, Reranking & Runner (Days 8–14)

| Day | Focus | Deliverable |
|-----|-------|-------------|
| 8 | **Retrieval metrics** | `core/metrics.py`: `dcg_at_k`, `ndcg_at_k`, `reciprocal_rank`, `average_precision`, `compute_retrieval_metrics` (Recall@K, Precision@K, MRR, NDCG@K, MAP) |
| 9 | **Generation metrics** | `core/metrics.py`: Faithfulness, Answer Relevance, Context Precision/Recall (LLM-as-judge stubs) |
| 10 | **System metrics** | `core/metrics.py`: Latency percentiles (p50/p95/p99), throughput, token cost tracking |
| 11 | **Reranked retriever** | `retrievers/reranked.py`: `RerankedRetriever` wrapping base retriever with `CrossEncoderClient` (sentence_transformers/Ollama) |
| 12 | **Evaluation runner** | `core/runner.py`: `EvaluationRunner` with semaphore concurrency, `run_evaluation`, `run_comparison` |
| 13 | **CLI commands** | `cli.py`: `eval run`, `eval compare`, `eval ci`, `eval baseline`, `config init/show/set-db` |
| 14 | **Unit tests** | `tests/unit/test_metrics.py`: 80%+ coverage for metrics module |

---

## Week 3: Reporters, Docker & CI (Days 15–21)

| Day | Focus | Deliverable |
|-----|-------|-------------|
| 15 | **JSON reporter** | `reporters/json.py`: `JSONReporter` with structured output |
| 16 | **HTML reporter** | `reporters/html.py`: `HTMLReporter` with Jinja2 template + Chart.js visualizations |
| 17 | **Markdown reporter** | `reporters/markdown.py`: `MarkdownReporter` for GitHub-friendly output |
| 18 | **CI reporter** | `reporters/ci.py`: `CIReporter` with threshold checks, GitHub Actions annotations (`::error`), exit code 1 on regression |
| 19 | **Docker** | `Dockerfile` (multi-stage), `docker-compose.yml` (postgres+pgvector, app, ollama), `.dockerignore` |
| 20 | **GitHub Actions CI** | `.github/workflows/ci.yml`: lint, typecheck, unit tests (80%), integration tests (Testcontainers), Docker build, Trivy, pip-audit |
| 21 | **Database init** | `scripts/init_db.sql`: pgvector extension, documents table, HNSW index, tsvector+GIN, evaluation_runs, query_results |

---

## Week 4: Benchmarks, Docs, Polish & Release (Days 22–30)

| Day | Focus | Deliverable |
|-----|-------|-------------|
| 22 | **Benchmark script** | `scripts/benchmark.py`: Automated eval across HotpotQA, SQuAD, MS MARCO with baseline save/compare |
| 23 | **Integration tests** | `tests/integration/`: Testcontainers PostgreSQL tests for dense/sparse/hybrid retrievers |
| 24 | **Documentation** | `docs/`: MkDocs with API reference, quickstart, configuration, CLI, retrievers, metrics, reporters |
| 25 | **Example configs** | `configs/`: `.env.example`, retriever configs, dataset samples |
| 26 | **README polish** | Complete `README.md`: architecture diagram, quickstart, metrics table, retriever comparison, project structure |
| 27 | **Security hardening** | Address Bandit findings: HuggingFace revision pin, SQL identifier validation, dependency updates |
| 28 | **Release prep** | `CHANGELOG.md`, version bump, GitHub Release draft, PyPI publish config |
| 29 | **Final testing** | Full CI pass, docker-compose up, benchmark run, regression test |
| 30 | **Release v0.1.0** | Tag `v0.1.0`, publish to PyPI, announce on GitHub/LinkedIn/X |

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
- [ ] No `Co-Authored-By` trailers
- [ ] Author: `Mohammed Amine ELBOUHALI <amineelbouhali6@gmail.com>`
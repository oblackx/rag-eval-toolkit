# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- Complete documentation site with MkDocs Material
- API reference for all modules (config, dataset, retriever, metrics, runner, retrievers, reporters, utils)
- Quickstart guide with Docker setup
- Configuration reference with all environment variables
- CLI reference with all commands and examples
- Retriever documentation (dense, sparse, hybrid, reranked)
- Metrics documentation (retrieval, generation, system)
- Reporters documentation (JSON, HTML, Markdown, CI)
- Contributing guide

### Changed
- Updated MkDocs configuration for Material theme
- Improved documentation navigation and structure

---

## [0.1.1] - 2026-11-28

### Security
- Fixed 12 vulnerable dependencies identified by pip-audit:
  - aiohttp 3.14.1 → 3.14.5 (CVE cookie/smuggling/untrusted input fixes)
  - certifi 2026.7.22 → 2026.11.20 (verification fix)
  - cryptography 49.0.0 → 50.0.2 (Bleichenbacher Oracle fix)
  - filelock 3.32.5 → 4.3.2 (locking/path traversal fixes)
  - h2 4.3.0 → 4.4.1 (HTTP/2 vulnerabilities)
  - msgpack 1.2.2 → 1.2.4 (CVE-2026-114613)
  - multidict 6.7.1 → 7.2.1 (PYSEC-2026-4244)
  - pyjwt 2.13.0 → 2.15.1 (token parsing/exception fixes)
  - setuptools 84.0.0 → 84.2.1 (path traversal GHSA-xmj3-9gf7-h52w)
  - soupsieve 2.9.2 → 4.1.3 (multiple CVE)
  - werkzeug 3.1.8 → 3.1.9 (Windows device names CVE-2026-102598)
  - pip 26.1.2 → 26.3 (PYSEC-2026-3721)
- Bandit SAST: 0 findings (clean)
- pip-audit SCA: 0 vulnerabilities (clean)

### Added
- GitHub Spec Kit integration with Copilot
- Project constitution (Evaluation-First, Plugin Architecture, Test-First, Config Over Code, Observability, Security)
- SDD workflow (specify→plan→tasks→implement→converge with review gates)
- 9 Copilot skills: constitution, specify, plan, tasks, implement, converge, clarify, analyze, checklist

---

## [0.1.0] - 2026-11-27

### Added
- **Core Infrastructure**
  - Dataset loading (JSONL, CSV, Hugging Face Hub)
  - DatasetSample and Dataset classes with filtering/splitting
  - BaseRetriever abstract interface with plugin registry
  - RetrievalResult and RetrievedDoc dataclasses

- **Retrievers**
  - DenseRetriever: pgvector + HNSW with EmbeddingClient (sentence_transformers, Ollama, OpenAI)
  - SparseRetriever: BM25 via PostgreSQL tsvector/tsquery with ts_rank_cd
  - HybridRetriever: Reciprocal Rank Fusion (RRF) combining sub-retrievers
  - RerankedRetriever: Cross-encoder reranking (sentence_transformers, Ollama)

- **Metrics**
  - Retrieval: Recall@K, Precision@K, MRR, NDCG@K, MAP
  - Generation: Faithfulness, Answer Relevance, Context Precision/Recall, Hallucination Rate (LLM-as-judge stubs)
  - System: Latency percentiles (p50/p95/p99), throughput, token cost tracking

- **Evaluation Runner**
  - EvaluationRunner with semaphore-based concurrency
  - run_evaluation() and run_comparison() convenience functions
  - Progress bar integration (Rich)
  - Baseline save/compare functionality

- **CLI (Typer)**
  - `rag-eval init` — Initialize configuration
  - `rag-eval config` — Show/init/set configuration
  - `rag-eval run` — Single evaluation
  - `rag-eval compare` — Multi-retriever comparison
  - `rag-eval baseline` — Baseline management
  - `rag-eval ci` — CI mode with regression gating
  - `rag-eval dataset` — Dataset utilities

- **Reporters**
  - JSONReporter: Structured JSON output
  - HTMLReporter: Interactive Chart.js visualizations (Recall@K, Precision@K, NDCG@K)
  - MarkdownReporter: GitHub-friendly tables
  - CIReporter: Threshold checks, GitHub Actions annotations, exit codes

- **Infrastructure**
  - Multi-stage Dockerfile (builder + runtime)
  - docker-compose.yml (PostgreSQL+pgvector, app, Ollama)
  - Database init script (pgvector, HNSW, tsvector+GIN, evaluation tables)
  - GitHub Actions CI workflow (lint, typecheck, unit tests 80%, integration tests, Docker, Trivy, pip-audit)
  - Benchmark script (HotpotQA, SQuAD, MS MARCO with baseline save/compare)
  - Testcontainers integration tests for all retrievers
  - Security hardening (Bandit clean, SQL identifier validation, HF revision pin)

- **Configuration**
  - Pydantic Settings with env/.env/CLI priority
  - Database, Embedding, Reranker, LLM, Retrieval, Evaluation, Observability, Output settings
  - Retriever-specific config objects

- **Developer Experience**
  - Structured logging (JSON/text)
  - Timing utilities (context manager, decorator)
  - Resilience patterns (retry, circuit breaker)
  - Pre-commit hooks (ruff, mypy)
  - Comprehensive type hints (strict mypy)

---

## [0.0.1] - 2026-11-20

### Added
- Initial project scaffold
- Basic project structure
- pyproject.toml with dependencies
- README with architecture overview
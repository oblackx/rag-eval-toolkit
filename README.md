# RAG Eval Toolkit

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.1.1-informational)](https://github.com/oblackx/rag-eval-toolkit/releases/tag/v0.1.1)
[![Tests](https://img.shields.io/badge/Tests-pytest-green)](https://pytest.org)

> **Production-grade RAG pipeline evaluation & benchmarking toolkit** — Measure, compare, and optimize retrieval-augmented generation systems with scientific rigor.

---

## 🎯 Why This Exists

Building a RAG system is easy. **Knowing if it actually works** is hard.

This toolkit gives you:
- **Standardized benchmarks** — Run reproducible evaluations across datasets
- **Multiple retrieval strategies** — Dense, sparse (BM25), hybrid, reranked — compare fairly
- **Rich metrics** — Recall@K, MRR, NDCG, faithfulness, answer relevance, latency, cost
- **CI/CD integration** — Gate merges on regression thresholds
- **Beautiful reports** — HTML/JSON/Markdown with per-query drilldowns

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        rag-eval-toolkit                         │
├─────────────────────────────────────────────────────────────────┤
│  CLI (Typer)          │  Core Engine          │  Reporters      │
│  ─────────────        │  ─────────────        │  ─────────      │
│  eval run             │  Retrievers           │  HTML Report    │
│  eval compare         │  - Dense (pgvector)   │  JSON Export    │
│  eval baseline        │  - Sparse (BM25)      │  Markdown       │
│  eval ci              │  - Hybrid (RRF)       │  CI Annotations │
│                       │  - Reranker (Cross)   │                 │
│                       │  Metrics Computer     │                 │
│                       │  Dataset Loader       │                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Installation

```bash
# From source (recommended)
git clone https://github.com/oblackx/rag-eval-toolkit.git
cd rag-eval-toolkit
pip install -e ".[dev]"

# Or with pipx for isolated CLI
pipx install git+https://github.com/oblackx/rag-eval-toolkit.git
```

### Configuration

```bash
# Initialize config in your project
rag-eval init

# Configure PostgreSQL/pgvector connection
rag-eval config --set-db postgresql://user:pass@localhost:5432/ragdb
```

### Run an Evaluation

```bash
# Basic evaluation against a dataset
rag-eval run --dataset hotpotqa --retriever hybrid --top-k 10

# Compare multiple retrievers
rag-eval compare --dataset squad --retrievers dense,sparse,hybrid,reranked

# CI mode (exits non-zero on regression)
rag-eval ci --baseline main --threshold recall@5:0.85
```

---

## 📊 Supported Metrics

| Category | Metrics |
|----------|---------|
| **Retrieval** | Recall@K, Precision@K, MRR, NDCG@K, MAP |
| **Generation** | Faithfulness, Answer Relevance, Context Precision, Context Recall |
| **System** | Latency (p50/p95/p99), Token Cost, Throughput |
| **Custom** | Pluggable metric interface for domain-specific needs |

---

## 🔧 Supported Retrievers

| Retriever | Description | Use Case |
|-----------|-------------|----------|
| `dense` | pgvector + embedding model | Semantic similarity |
| `sparse` | BM25 (PostgreSQL tsvector) | Keyword/exact match |
| `hybrid` | RRF (Reciprocal Rank Fusion) | Best of both worlds |
| `reranked` | Cross-encoder reranking | Highest precision |

---

## 📁 Project Structure

```
rag-eval-toolkit/
├── src/
│   └── rag_eval/
│       ├── __init__.py
│       ├── cli.py              # Typer CLI entry point
│       ├── config/
│       │   ├── __init__.py
│       │   └── settings.py     # Pydantic settings
│       ├── core/
│       │   ├── __init__.py
│       │   ├── dataset.py      # Dataset loading/validation
│       │   ├── retriever.py    # Base retriever interface
│       │   ├── metrics.py      # Metric computations
│       │   └── runner.py       # Evaluation orchestration
│       ├── retrievers/
│       │   ├── __init__.py
│       │   ├── base.py         # Abstract base class
│       │   ├── dense.py        # pgvector dense retrieval
│       │   ├── sparse.py       # BM25 sparse retrieval
│       │   ├── hybrid.py       # RRF hybrid retrieval
│       │   └── reranked.py     # Cross-encoder reranking
│       ├── reporters/
│       │   ├── __init__.py
│       │   ├── base.py         # Abstract reporter
│       │   ├── html.py         # HTML report generator
│       │   ├── json.py         # JSON export
│       │   ├── markdown.py     # Markdown report
│       │   └── ci.py           # CI annotations
│       └── utils/
│           ├── __init__.py
│           ├── logging.py      # Structured logging
│           └── timing.py       # Latency measurement
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── datasets/                   # Sample datasets (gitignored large files)
├── docs/
├── scripts/
├── pyproject.toml
├── .env.example
├── .gitignore
├── LICENSE
├── DAILY_PLAN.md
└── README.md
```

---

## 🛠 Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=rag_eval --cov-report=html

# Lint & format
ruff check .
ruff format .

# Type check
mypy src/

# Build docs
mkdocs serve
```

---

## 📄 License

MIT License – see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Mohammed Amine ELBOUHALI**  
Computer Engineering Student | Full-Stack & AI/RAG Developer  
GitHub: [@oblackx](https://github.com/oblackx)  
Email: amineelbouhali6@gmail.com
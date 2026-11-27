# RAG Eval Toolkit

> **Production-grade RAG pipeline evaluation & benchmarking toolkit** — Measure, compare, and optimize retrieval-augmented generation systems with scientific rigor.

## Quick Links

- [Quickstart](quickstart.md) — Get running in 5 minutes
- [Configuration](configuration.md) — Database, embeddings, rerankers, LLMs
- [CLI Reference](cli.md) — All commands and options
- [Retrievers](retrievers.md) — Dense, Sparse, Hybrid, Reranked
- [Metrics](metrics.md) — Retrieval, Generation, System metrics
- [Reporters](reporters.md) — HTML, JSON, Markdown, CI
- [API Reference](api/index.md) — Complete API documentation

## Why This Exists

Building a RAG system is easy. **Knowing if it actually works** is hard.

This toolkit gives you:

- **Standardized benchmarks** — Run reproducible evaluations across HotpotQA, SQuAD, MS MARCO
- **Multiple retrieval strategies** — Dense, sparse (BM25), hybrid (RRF), reranked — compare fairly
- **Rich metrics** — Recall@K, MRR, NDCG, faithfulness, answer relevance, latency, cost
- **CI/CD integration** — Gate merges on regression thresholds with GitHub Actions annotations
- **Beautiful reports** — HTML/JSON/Markdown with per-query drilldowns and Chart.js visualizations

## Architecture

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

## Installation

```bash
# From source (recommended)
git clone https://github.com/oblackx/rag-eval-toolkit.git
cd rag-eval-toolkit
pip install -e ".[dev]"

# Or with pipx for isolated CLI
pipx install git+https://github.com/oblackx/rag-eval-toolkit.git
```

## Quick Example

```bash
# Initialize config
rag-eval init

# Configure PostgreSQL/pgvector
rag-eval config --set-db postgresql://user:pass@localhost:5432/ragdb

# Run evaluation
rag-eval run --dataset hotpotqa --retriever hybrid --top-k 10

# Compare retrievers
rag-eval compare --dataset squad --retrievers dense,sparse,hybrid,reranked

# CI mode (exits non-zero on regression)
rag-eval ci --baseline main --threshold recall@5:0.85
```

## Supported Metrics

| Category | Metrics |
|----------|---------|
| **Retrieval** | Recall@K, Precision@K, MRR, NDCG@K, MAP |
| **Generation** | Faithfulness, Answer Relevance, Context Precision, Context Recall |
| **System** | Latency (p50/p95/p99), Token Cost, Throughput (QPS) |

## Supported Retrievers

| Retriever | Description | Use Case |
|-----------|-------------|----------|
| `dense` | pgvector + embedding model | Semantic similarity search |
| `sparse` | BM25 (PostgreSQL tsvector) | Keyword/exact match |
| `hybrid` | RRF (Reciprocal Rank Fusion) | Best of both worlds |
| `reranked` | Cross-encoder reranking | Highest precision |

## Requirements

- Python 3.11+
- PostgreSQL 16+ with pgvector extension
- Optional: Ollama, OpenAI, or Anthropic API keys for remote models

## License

MIT License – see [LICENSE](../LICENSE) for details.

## Author

**Mohammed Amine ELBOUHALI**  
Computer Engineering Student | Full-Stack & AI/RAG Developer  
GitHub: [@oblackx](https://github.com/oblackx)  
Email: amineelbouhali6@gmail.com
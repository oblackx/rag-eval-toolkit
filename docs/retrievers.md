# Retrievers

RAG Eval Toolkit provides four retrieval strategies, each with different trade-offs.

## Overview

| Retriever | Type | Best For | Latency | Precision |
|-----------|------|----------|---------|-----------|
| `dense` | Vector (pgvector) | Semantic similarity | Medium | High |
| `sparse` | BM25 (tsvector) | Keyword/exact match | Low | Medium |
| `hybrid` | RRF fusion | General purpose | Medium | High |
| `reranked` | Cross-encoder | Maximum precision | High | Highest |

---

## Dense Retriever (`dense`)

Semantic vector search using PostgreSQL + pgvector with HNSW index.

### How It Works

1. Query text → Embedding model → Vector
2. Vector search in pgvector (cosine similarity)
3. Return top-K documents by similarity score

### Configuration

```python
config = {
    "table": "documents",           # Table name
    "embedding_column": "embedding", # Vector column
    "content_column": "content",     # Text column
    "id_column": "id",               # Primary key
    "metadata_column": "metadata",   # JSONB column
}
```

### Embedding Providers

| Provider | Model | Use Case |
|----------|-------|----------|
| `sentence_transformers` | `all-MiniLM-L6-v2` (384-dim) | Local, fast, no API |
| `sentence_transformers` | `all-mpnet-base-v2` (768-dim) | Higher quality |
| `ollama` | `nomic-embed-text` | Local LLM embeddings |
| `openai` | `text-embedding-3-small` | 1536-dim, high quality |
| `openai` | `text-embedding-3-large` | 3072-dim, best quality |

### Requirements

- PostgreSQL 16+ with `pgvector` extension
- HNSW index on embedding column: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`

### Example

```python
from rag_eval.retrievers.dense import DenseRetriever

retriever = DenseRetriever({
    "table": "documents",
    "embedding_column": "embedding",
})
await retriever.initialize()

result = await retriever.retrieve("machine learning", top_k=10)
for doc in result.docs:
    print(f"{doc.rank}. [{doc.score:.3f}] {doc.content[:80]}...")
```

---

## Sparse Retriever (`sparse`)

BM25 full-text search using PostgreSQL's native `tsvector`/`tsquery`.

### How It Works

1. Documents: `content` → `to_tsvector('english', content)` → `tsv` column (auto-generated)
2. Query: Natural language → `tsquery` (AND-joined terms)
3. Rank: `ts_rank_cd(tsv, tsquery)` (BM25 variant)
4. Return top-K by BM25 score

### Configuration

```python
config = {
    "table": "documents",
    "content_column": "content",
    "tsvector_column": "tsv",      # Generated column
    "id_column": "id",
    "metadata_column": "metadata",
    "language": "english",          # Text search config
}
```

### Features

- **Automatic tsvector**: Generated column stays in sync
- **GIN index**: Fast full-text search
- **Metadata filtering**: JSONB `->>` operator
- **Language support**: Any PostgreSQL text search config

### Example

```python
from rag_eval.retrievers.sparse import SparseRetriever

retriever = SparseRetriever({
    "table": "documents",
    "tsvector_column": "tsv",
})
await retriever.initialize()

# Keyword search
result = await retriever.retrieve("transformer attention", top_k=10)

# With metadata filter
result = await retriever.retrieve(
    "neural network",
    top_k=10,
    filter={"category": "technology"}
)
```

---

## Hybrid Retriever (`hybrid`)

Reciprocal Rank Fusion (RRF) combining multiple retrievers.

### How It Works

1. Run sub-retrievers in parallel (dense + sparse)
2. Collect ranked lists from each
3. Fuse using RRF: `score = Σ 1/(k + rank_i)`
4. Re-rank by fused score
5. Return top-K

### RRF Formula

```
RRF(d) = Σ 1 / (k + rank_i(d))
```

Where:
- `k` = 60 (default, tunable)
- `rank_i(d)` = rank of document `d` in retriever `i`

### Configuration

```python
config = {
    "retrievers": ["dense", "sparse"],  # Sub-retrievers
    "rrf_k": 60,                         # RRF constant
    "sub_top_k": 50,                     # Candidates per sub-retriever
    "dense_config": {...},               # Dense config
    "sparse_config": {...},              # Sparse config
}
```

### Why RRF?

- No score normalization needed
- Works with any retriever combination
- Theoretically grounded (Cormack et al., 2009)
- Robust to score distribution differences

### Example

```python
from rag_eval.retrievers.hybrid import HybridRetriever

retriever = HybridRetriever({
    "retrievers": ["dense", "sparse"],
    "rrf_k": 60,
    "dense_config": {"table": "documents"},
    "sparse_config": {"table": "documents", "tsvector_column": "tsv"},
})
await retriever.initialize()

result = await retriever.retrieve("rag evaluation metrics", top_k=10)
```

---

## Reranked Retriever (`reranked`)

Two-stage: retrieve candidates → rerank with cross-encoder.

### How It Works

1. Base retriever (hybrid/dense) gets top-N candidates (default 50)
2. Cross-encoder scores each (query, candidate) pair
3. Re-rank by cross-encoder score
4. Return top-K (default 10)

### Configuration

```python
config = {
    "base_retriever": "hybrid",      # Base retriever name
    "base_config": {...},            # Base retriever config
    "top_k": 50,                     # Candidates to rerank
    "final_top_k": 10,               # Final results
}
```

### Cross-Encoder Providers

| Provider | Model | Use Case |
|----------|-------|----------|
| `sentence_transformers` | `ms-marco-MiniLM-L-6-v2` | Fast, local |
| `sentence_transformers` | `ms-marco-MiniLM-L-12-v2` | Better quality |
| `ollama` | `llama3.1:8b` | LLM-based reranking |

### Example

```python
from rag_eval.retrievers.reranked import RerankedRetriever

retriever = RerankedRetriever({
    "base_retriever": "hybrid",
    "base_config": {
        "retrievers": ["dense", "sparse"],
        "dense_config": {"table": "documents"},
        "sparse_config": {"table": "documents", "tsvector_column": "tsv"},
    },
    "top_k": 50,
    "final_top_k": 10,
})
await retriever.initialize()

result = await retriever.retrieve("what is rag evaluation", top_k=10)
```

---

## Choosing a Retriever

| Scenario | Recommended |
|----------|-------------|
| Semantic search, general QA | `hybrid` |
| Exact keyword matching | `sparse` |
| Maximum precision (slower) | `reranked` |
| Fast semantic search | `dense` |
| No embeddings infrastructure | `sparse` |
| Production with GPU | `reranked` (with GPU cross-encoder) |

---

## Custom Retrievers

Implement `BaseRetriever` interface:

```python
from rag_eval.core.retriever import BaseRetriever, RetrievalResult
from rag_eval.retrievers.base import BaseRetriever

class MyRetriever(BaseRetriever):
    name = "my_retriever"
    
    async def initialize(self):
        # Setup connections
        pass
    
    async def retrieve(self, query: str, top_k: int = 10, **kwargs) -> RetrievalResult:
        # Your retrieval logic
        return RetrievalResult(query=query, docs=[], retriever_name=self.name)
    
    async def close(self):
        # Cleanup
        pass

# Register
from rag_eval.core.retriever import register_retriever
register_retriever("my_retriever", MyRetriever)

# Use via CLI
rag-eval run --dataset hotpotqa --retriever my_retriever
```
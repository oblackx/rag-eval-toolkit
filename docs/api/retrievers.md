# rag_eval.retrievers

Retriever implementations.

## Modules

- `rag_eval.retrievers.dense` — Dense vector retrieval (pgvector)
- `rag_eval.retrievers.sparse` — Sparse BM25 retrieval (tsvector)
- `rag_eval.retrievers.hybrid` — Hybrid RRF retrieval
- `rag_eval.retrievers.reranked` — Cross-encoder reranking
- `rag_eval.retrievers.base` — Base classes

---

## DenseRetriever

```python
from rag_eval.retrievers.dense import DenseRetriever, EmbeddingClient
```

### `DenseRetriever`

pgvector-based dense vector retrieval with HNSW index.

```python
retriever = DenseRetriever({
    "table": "documents",
    "embedding_column": "embedding",
    "content_column": "content",
    "id_column": "id",
    "metadata_column": "metadata",
})
await retriever.initialize()

result = await retriever.retrieve("machine learning", top_k=10)
```

#### Config

| Key | Default | Description |
|-----|---------|-------------|
| `table` | `"documents"` | Table name |
| `embedding_column` | `"embedding"` | Vector column |
| `content_column` | `"content"` | Text column |
| `id_column` | `"id"` | Primary key |
| `metadata_column` | `"metadata"` | JSONB column |

#### EmbeddingClient

Unified embedding client supporting multiple providers.

```python
client = EmbeddingClient({
    "provider": "sentence_transformers",  # or "ollama", "openai"
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "batch_size": 32,
    "base_url": "http://localhost:11434",  # for ollama
    "api_key": "sk-...",  # for openai
})
await client.initialize()

embeddings = await client.embed(["text 1", "text 2"])
single = await client.embed_single("query text")
await client.close()
```

#### Providers

| Provider | Models | Requirements |
|----------|--------|--------------|
| `sentence_transformers` | `all-MiniLM-L6-v2` (384d), `all-mpnet-base-v2` (768d) | `pip install sentence-transformers` |
| `ollama` | `nomic-embed-text`, `mxbai-embed-large` | Ollama running |
| `openai` | `text-embedding-3-small` (1536d), `text-embedding-3-large` (3072d) | OpenAI API key |

---

## SparseRetriever

```python
from rag_eval.retrievers.sparse import SparseRetriever
```

### `SparseRetriever`

BM25 retrieval using PostgreSQL `tsvector`/`tsquery`.

```python
retriever = SparseRetriever({
    "table": "documents",
    "content_column": "content",
    "tsvector_column": "tsv",
    "id_column": "id",
    "metadata_column": "metadata",
    "language": "english",
})
await retriever.initialize()

result = await retriever.retrieve("transformer attention", top_k=10)
result = await retriever.retrieve("neural network", top_k=10, filter={"category": "tech"})
```

#### Config

| Key | Default | Description |
|-----|---------|-------------|
| `table` | `"documents"` | Table name |
| `content_column` | `"content"` | Text column |
| `tsvector_column` | `"tsv"` | Generated tsvector column |
| `id_column` | `"id"` | Primary key |
| `metadata_column` | `"metadata"` | JSONB column |
| `language` | `"english"` | Text search config |

#### Query Processing

Natural language → `tsquery` (AND-joined terms):
- "machine learning" → `'machine' & 'learning'`
- Special chars escaped automatically

---

## HybridRetriever

```python
from rag_eval.retrievers.hybrid import HybridRetriever, reciprocal_rank_fusion
```

### `HybridRetriever`

Reciprocal Rank Fusion (RRF) of multiple sub-retrievers.

```python
retriever = HybridRetriever({
    "retrievers": ["dense", "sparse"],
    "rrf_k": 60,
    "sub_top_k": 50,
    "dense_config": {"table": "documents"},
    "sparse_config": {"table": "documents", "tsvector_column": "tsv"},
})
await retriever.initialize()

result = await retriever.retrieve("rag evaluation metrics", top_k=10)
```

#### Config

| Key | Default | Description |
|-----|---------|-------------|
| `retrievers` | `["dense", "sparse"]` | Sub-retriever names |
| `rrf_k` | `60` | RRF constant |
| `sub_top_k` | `50` | Candidates per sub-retriever |
| `{name}_config` | `{}` | Per-retriever config |

#### `reciprocal_rank_fusion(results, k=60) -> list[RetrievedDoc]`

Standalone RRF function.

```python
from rag_eval.core.retriever import RetrievalResult, RetrievedDoc
from rag_eval.retrievers.hybrid import reciprocal_rank_fusion

result1 = RetrievalResult(query="q", docs=[...], retriever_name="dense", latency_ms=10)
result2 = RetrievalResult(query="q", docs=[...], retriever_name="sparse", latency_ms=15)

fused = reciprocal_rank_fusion([result1, result2], k=60)
# Returns re-ranked RetrievedDoc list with updated ranks
```

#### RRF Formula

```
RRF(d) = Σ 1 / (k + rank_i(d))
```

Where `k=60` (default), `rank_i(d)` is rank in retriever `i`.

---

## RerankedRetriever

```python
from rag_eval.retrievers.reranked import RerankedRetriever, CrossEncoderClient
```

### `RerankedRetriever`

Two-stage: base retriever → cross-encoder rerank.

```python
retriever = RerankedRetriever({
    "base_retriever": "hybrid",
    "base_config": {
        "retrievers": ["dense", "sparse"],
        "dense_config": {"table": "documents"},
        "sparse_config": {"table": "documents", "tsvector_column": "tsv"},
    },
    "top_k": 50,        # Candidates to rerank
    "final_top_k": 10,  # Final results
})
await retriever.initialize()

result = await retriever.retrieve("what is rag evaluation", top_k=10)
```

#### Config

| Key | Default | Description |
|-----|---------|-------------|
| `base_retriever` | `"hybrid"` | Base retriever name |
| `base_config` | `{}` | Base retriever config |
| `top_k` | `50` | Candidates for reranking |
| `final_top_k` | `10` | Final output count |

### `CrossEncoderClient`

Cross-encoder reranking client.

```python
client = CrossEncoderClient({
    "provider": "sentence_transformers",  # or "ollama"
    "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "base_url": "http://localhost:11434",  # for ollama
})
await client.initialize()

scores = await client.rerank("query", ["doc1 content", "doc2 content"])
# Returns list of relevance scores (0-1)
await client.close()
```

#### Providers

| Provider | Models | Requirements |
|----------|--------|--------------|
| `sentence_transformers` | `ms-marco-MiniLM-L-6-v2`, `ms-marco-MiniLM-L-12-v2` | `pip install sentence-transformers` |
| `ollama` | `llama3.1:8b` (prompt-based) | Ollama running |

---

## Base Classes

```python
from rag_eval.retrievers.base import BaseRetriever, BaseVectorRetriever
```

### `BaseRetriever`

Abstract base for all retrievers.

```python
class BaseRetriever(ABC):
    name: str = "base"
    
    def __init__(self, config: dict[str, Any] = None):
        self.config = config or {}
    
    @abstractmethod
    async def initialize(self): ...
    
    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 10, **kwargs) -> RetrievalResult: ...
    
    async def retrieve_batch(self, queries: list[str], top_k: int = 10, **kwargs) -> list[RetrievalResult]: ...
    
    @abstractmethod
    async def close(self): ...
    
    def get_config_summary(self) -> dict[str, Any]: ...
```

### `BaseVectorRetriever`

Base for vector-based retrievers (dense, hybrid).

```python
class BaseVectorRetriever(BaseRetriever):
    @abstractmethod
    async def _embed_query(self, query: str) -> list[float]: ...
    
    @abstractmethod
    async def _search_vectors(self, query_embedding: list[float], top_k: int, **kwargs) -> RetrievalResult: ...
```

---

## Registry

```python
from rag_eval.core.retriever import register_retriever, get_retriever, list_retrievers

# Register custom
register_retriever("my_retriever", MyRetriever)

# Get instance
retriever = get_retriever("dense", {"table": "docs"})

# List all
print(list_retrievers())
# ['dense', 'sparse', 'hybrid', 'reranked', 'my_retriever']
```
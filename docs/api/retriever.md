# rag_eval.core.retriever

Base retriever interface and core data structures.

## Classes

### `RetrievedDoc`

A single retrieved document with score and metadata.

```python
from rag_eval.core.retriever import RetrievedDoc

doc = RetrievedDoc(
    id="doc_123",
    content="RAG combines retrieval with generation...",
    score=0.92,
    metadata={"source": "wiki", "page": "RAG"},
    rank=1,
)
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Document identifier |
| `content` | `str` | Document text content |
| `score` | `float` | Relevance score (higher = more relevant) |
| `metadata` | `dict[str, Any]` | Additional metadata |
| `rank` | `int` | Position in ranked results (1-indexed) |

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `to_dict()` | `dict` | Serialize to dictionary |

---

### `RetrievalResult`

Complete result for a single query.

```python
from rag_eval.core.retriever import RetrievalResult, RetrievedDoc

result = RetrievalResult(
    query="what is rag evaluation",
    docs=[doc1, doc2, doc3],
    retriever_name="hybrid",
    latency_ms=145.2,
    metadata={"sub_retrievers": ["dense", "sparse"]},
)
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `query` | `str` | Original query |
| `docs` | `list[RetrievedDoc]` | Retrieved documents (ranked) |
| `retriever_name` | `str` | Name of retriever used |
| `latency_ms` | `float` | Retrieval latency |
| `metadata` | `dict[str, Any]` | Additional info |

#### Properties

| Property | Type | Description |
|----------|------|-------------|
| `num_results` | `int` | Number of retrieved documents |

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `to_dict()` | `dict` | Serialize to dictionary |

---

### `BaseRetriever` (ABC)

Abstract base class for all retrievers.

```python
from rag_eval.core.retriever import BaseRetriever, RetrievalResult
from typing import Any

class MyRetriever(BaseRetriever):
    name = "my_retriever"
    
    def __init__(self, config: dict[str, Any] = None):
        super().__init__(config)
        # Initialize with config
    
    async def initialize(self):
        """Setup connections, load models, etc."""
        pass
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        """Retrieve top-K documents for query."""
        # Your retrieval logic
        return RetrievalResult(query=query, docs=[], retriever_name=self.name)
    
    async def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = 10,
        **kwargs,
    ) -> list[RetrievalResult]:
        """Batch retrieval (default: sequential)."""
        results = []
        for query in queries:
            results.append(await self.retrieve(query, top_k, **kwargs))
        return results
    
    async def close(self):
        """Cleanup connections, models."""
        pass
    
    def get_config_summary(self) -> dict[str, Any]:
        """Return configuration for logging/reporting."""
        return {"name": self.name, "type": self.__class__.__name__}
```

#### Required Methods

| Method | Description |
|--------|-------------|
| `initialize()` | Async setup (connections, models) |
| `retrieve(query, top_k, **kwargs)` | Single query retrieval |
| `close()` | Async cleanup |

#### Optional Methods

| Method | Default | Description |
|--------|---------|-------------|
| `retrieve_batch(queries, top_k, **kwargs)` | Sequential `retrieve` | Batch optimization |
| `get_config_summary()` | Basic info | Configuration summary |

---

### Registry Functions

#### `register_retriever(name, retriever_class)`

Register a custom retriever.

```python
from rag_eval.core.retriever import register_retriever
from rag_eval.core.retriever import BaseRetriever

class MyRetriever(BaseRetriever):
    name = "my_retriever"
    # ...

register_retriever("my_retriever", MyRetriever)
```

#### `get_retriever(name, config=None)`

Get retriever instance by name.

```python
from rag_eval.core.retriever import get_retriever

# Built-in retrievers
retriever = get_retriever("dense", {"table": "documents"})
retriever = get_retriever("sparse", {"table": "documents", "tsvector_column": "tsv"})
retriever = get_retriever("hybrid", {"retrievers": ["dense", "sparse"]})
retriever = get_retriever("reranked", {"base_retriever": "hybrid"})

# Custom retriever
retriever = get_retriever("my_retriever", {...})
```

#### `list_retrievers()`

List available retriever names.

```python
from rag_eval.core.retriever import list_retrievers

print(list_retrievers())
# ['dense', 'sparse', 'hybrid', 'reranked', 'my_retriever']
```

---

### Usage Pattern

```python
import asyncio
from rag_eval.core.retriever import get_retriever

async def main():
    # Get retriever
    retriever = get_retriever("hybrid", {
        "retrievers": ["dense", "sparse"],
        "dense_config": {"table": "documents"},
        "sparse_config": {"table": "documents", "tsvector_column": "tsv"},
    })
    
    # Initialize
    await retriever.initialize()
    
    try:
        # Retrieve
        result = await retriever.retrieve("machine learning", top_k=10)
        
        print(f"Query: {result.query}")
        print(f"Latency: {result.latency_ms:.1f}ms")
        print(f"Results: {result.num_results}")
        
        for doc in result.docs:
            print(f"  {doc.rank}. [{doc.score:.3f}] {doc.content[:80]}...")
    
    finally:
        # Cleanup
        await retriever.close()

asyncio.run(main())
```

---

### Built-in Retrievers

| Name | Class | Module |
|------|-------|--------|
| `dense` | `DenseRetriever` | `rag_eval.retrievers.dense` |
| `sparse` | `SparseRetriever` | `rag_eval.retrievers.sparse` |
| `hybrid` | `HybridRetriever` | `rag_eval.retrievers.hybrid` |
| `reranked` | `RerankedRetriever` | `rag_eval.retrievers.reranked` |
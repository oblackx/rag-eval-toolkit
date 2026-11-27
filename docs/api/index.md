# API Reference

Complete API documentation for RAG Eval Toolkit.

## Modules

- [`rag_eval.config`](config.md) — Configuration management
- [`rag_eval.core.dataset`](dataset.md) — Dataset loading and validation
- [`rag_eval.core.retriever`](retriever.md) — Base retriever interface
- [`rag_eval.core.metrics`](metrics.md) — Metric computations
- [`rag_eval.core.runner`](runner.md) — Evaluation orchestration
- [`rag_eval.retrievers`](retrievers.md) — Retriever implementations
- [`rag_eval.reporters`](reporters.md) — Report generators
- [`rag_eval.utils`](utils.md) — Logging, timing, resilience

## Quick Reference

### Core Classes

| Class | Module | Description |
|-------|--------|-------------|
| `Dataset` | `core.dataset` | Evaluation dataset container |
| `DatasetSample` | `core.dataset` | Single QA sample |
| `BaseRetriever` | `core.retriever` | Abstract retriever interface |
| `RetrievalResult` | `core.retriever` | Retrieval output |
| `RetrievedDoc` | `core.retriever` | Single retrieved document |
| `EvaluationConfig` | `core.runner` | Evaluation configuration |
| `EvaluationResult` | `core.runner` | Complete evaluation output |
| `EvaluationRunner` | `core.runner` | Orchestrates evaluations |
| `RetrievalMetrics` | `core.metrics` | Retrieval quality metrics |
| `SystemMetrics` | `core.metrics` | Performance metrics |
| `GenerationMetrics` | `core.metrics` | LLM-as-judge metrics |

### Retriever Classes

| Class | Module | Description |
|-------|--------|-------------|
| `DenseRetriever` | `retrievers.dense` | pgvector dense retrieval |
| `SparseRetriever` | `retrievers.sparse` | BM25 sparse retrieval |
| `HybridRetriever` | `retrievers.hybrid` | RRF hybrid retrieval |
| `RerankedRetriever` | `retrievers.reranked` | Cross-encoder reranking |

### Reporter Classes

| Class | Module | Description |
|-------|--------|-------------|
| `JSONReporter` | `reporters.json` | JSON output |
| `HTMLReporter` | `reporters.html` | HTML with Chart.js |
| `MarkdownReporter` | `reporters.markdown` | GitHub Markdown |
| `CIReporter` | `reporters.ci` | CI annotations |

---

## Usage Patterns

### Basic Evaluation

```python
import asyncio
from rag_eval.core import Dataset, load_dataset
from rag_eval.core.runner import run_evaluation
from rag_eval.reporters import get_reporter

async def main():
    # Load dataset
    dataset = load_dataset("hotpotqa", format="huggingface", split="validation")
    
    # Run evaluation
    result = await run_evaluation(
        dataset=dataset,
        retriever_name="hybrid",
        top_k=10,
    )
    
    # Generate reports
    for format in ["json", "html", "md"]:
        reporter = get_reporter(format)
        reporter.generate(result, Path("./reports"))
    
    print(result.retrieval_metrics)

asyncio.run(main())
```

### Compare Retrievers

```python
from rag_eval.core.runner import run_comparison

results = await run_comparison(
    dataset=dataset,
    retriever_names=["dense", "sparse", "hybrid", "reranked"],
    top_k=10,
)

for name, result in results.items():
    print(f"{name}: {result.retrieval_metrics}")
```

### Custom Retriever

```python
from rag_eval.core.retriever import BaseRetriever, RetrievalResult, register_retriever

class MyRetriever(BaseRetriever):
    name = "my_retriever"
    
    async def initialize(self):
        pass
    
    async def retrieve(self, query, top_k=10, **kwargs):
        return RetrievalResult(query=query, docs=[], retriever_name=self.name)
    
    async def close(self):
        pass

register_retriever("my_retriever", MyRetriever)
```

### Custom Metrics

```python
from rag_eval.core.metrics import compute_retrieval_metrics

# Built-in
metrics = compute_retrieval_metrics(results, dataset, k_values=[1, 5, 10])

# Custom
def my_metric(results, dataset):
    return {"custom_score": 0.95}

all_metrics = {**metrics.to_dict(), **my_metric(results, dataset)}
```

---

## Configuration

```python
from rag_eval.config import Settings, settings

# Global settings (from .env)
print(settings.database.url)
print(settings.embedding.provider)

# Custom settings
custom = Settings(
    database__url="postgresql://...",
    embedding__provider="openai",
    retrieval__default_top_k=20,
)
```

---

## CLI Programmatic Usage

```python
from rag_eval.cli import app
import typer

# Invoke CLI commands programmatically
app(["run", "--dataset", "hotpotqa", "--retriever", "hybrid"])
```

---

## Error Handling

```python
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

try:
    result = await run_evaluation(...)
except ConnectionError as e:
    logger.error("Database connection failed", error=str(e))
    raise
except ValueError as e:
    logger.error("Configuration error", error=str(e))
    raise
```

---

## Type Hints

All public APIs include type hints. Use with mypy:

```bash
mypy src/
```

---

## Version

```python
import rag_eval
print(rag_eval.__version__)  # "0.1.0"
```
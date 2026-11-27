# rag_eval.core.runner

Evaluation orchestration and execution.

## Classes

### `EvaluationConfig`

Configuration for a single evaluation run.

```python
from rag_eval.core.runner import EvaluationConfig
from rag_eval.core.dataset import Dataset

config = EvaluationConfig(
    dataset=dataset,
    retriever_name="hybrid",
    retriever_config={"retrievers": ["dense", "sparse"]},
    top_k=10,
    metrics=["recall@5", "recall@10", "mrr"],
    batch_size=1,
    include_generation=False,
)
```

#### Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dataset` | `Dataset` | Required | Evaluation dataset |
| `retriever_name` | `str` | Required | Retriever to evaluate |
| `retriever_config` | `dict[str, Any]` | `{}` | Retriever-specific config |
| `top_k` | `int` | `10` | Top-K documents |
| `metrics` | `list[str]` | `[]` | Metrics to compute |
| `batch_size` | `int` | `1` | Concurrent queries |
| `include_generation` | `bool` | `False` | Compute generation metrics |

---

### `EvaluationResult`

Complete evaluation output.

```python
from rag_eval.core.runner import EvaluationResult
from rag_eval.core.metrics import RetrievalMetrics, SystemMetrics

result = EvaluationResult(
    run_id="a1b2c3d4",
    config=config,
    retriever_name="hybrid",
    results=[retrieval_result1, ...],
    retrieval_metrics=RetrievalMetrics(...),
    system_metrics=SystemMetrics(...),
    metadata={"git_commit": "abc123"},
)
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `run_id` | `str` | Unique run identifier (8 chars) |
| `config` | `EvaluationConfig` | Run configuration |
| `retriever_name` | `str` | Evaluated retriever |
| `results` | `list[RetrievalResult]` | Per-query results |
| `retrieval_metrics` | `RetrievalMetrics` | Aggregated retrieval metrics |
| `system_metrics` | `SystemMetrics` | Performance metrics |
| `metadata` | `dict[str, Any]` | Additional metadata |

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `to_dict()` | `dict` | Serialize for JSON export |

```python
data = result.to_dict()
# {
#   "run_id": "a1b2c3d4",
#   "retriever": "hybrid",
#   "config": {"dataset": "hotpotqa", "top_k": 10, "batch_size": 1},
#   "retrieval_metrics": {"recall@5": 0.72, "mrr": 0.58, ...},
#   "system_metrics": {"latency_ms": 145.2, "throughput_qps": 6.89, ...},
#   "metadata": {"git_commit": "abc123"},
#   "num_queries": 100
# }
```

---

### `EvaluationRunner`

Orchestrates evaluation execution.

```python
from rag_eval.core.runner import EvaluationRunner, EvaluationConfig
from rich.progress import Progress

config = EvaluationConfig(...)

# Context manager (auto-initializes/closes retriever)
async with EvaluationRunner(config) as runner:
    result = await runner.run(progress=progress)

# Or manual
runner = EvaluationRunner(config)
await runner.__aenter__()
try:
    result = await runner.run()
finally:
    await runner.__aexit__(None, None, None)
```

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `__aenter__()` | `self` | Initialize retriever |
| `__aexit__()` | — | Close retriever |
| `run(progress=None)` | `EvaluationResult` | Run full evaluation |
| `run_batch(queries)` | `list[RetrievalResult]` | Batch retrieval |

#### `run(progress=None)`

Executes evaluation with progress tracking.

```python
from rich.progress import Progress

with Progress() as progress:
    result = await runner.run(progress=progress)
```

**Features:**
- Semaphore-based concurrency control (`batch_size`)
- Progress bar integration (Rich)
- Automatic sample_id injection for metrics
- Metrics computation (retrieval + system)

---

## Convenience Functions

### `run_evaluation(dataset, retriever_name, retriever_config=None, top_k=10, batch_size=1, progress=None) -> EvaluationResult`

Run a single evaluation (recommended).

```python
from rag_eval.core.runner import run_evaluation
from rag_eval.core import load_dataset

dataset = load_dataset("hotpotqa", format="huggingface", split="validation")

result = await run_evaluation(
    dataset=dataset,
    retriever_name="hybrid",
    retriever_config={"retrievers": ["dense", "sparse"]},
    top_k=10,
    batch_size=4,  # 4 concurrent queries
)

print(result.retrieval_metrics)
# MRR=0.5800 | MAP=0.5100 | Recall@1=0.3500 | Recall@5=0.7200 | NDCG@1=0.3500 | NDCG@5=0.6200
```

---

### `run_comparison(dataset, retriever_names, retriever_configs=None, top_k=10, batch_size=1) -> dict[str, EvaluationResult]`

Compare multiple retrievers on the same dataset.

```python
from rag_eval.core.runner import run_comparison

results = await run_comparison(
    dataset=dataset,
    retriever_names=["dense", "sparse", "hybrid", "reranked"],
    retriever_configs={
        "dense": {"table": "documents"},
        "hybrid": {"retrievers": ["dense", "sparse"], "rrf_k": 60},
        "reranked": {"base_retriever": "hybrid", "top_k": 50},
    },
    top_k=10,
    batch_size=4,
)

for name, result in results.items():
    print(f"{name}: {result.retrieval_metrics}")
```

**Returns:** Dict mapping retriever name → `EvaluationResult`

---

## Usage Examples

### Basic Evaluation

```python
import asyncio
from rag_eval.core import load_dataset
from rag_eval.core.runner import run_evaluation
from rag_eval.reporters import get_reporter
from pathlib import Path

async def main():
    # Load dataset
    dataset = load_dataset("hotpotqa", format="huggingface", split="validation")
    
    # Run evaluation
    result = await run_evaluation(
        dataset=dataset,
        retriever_name="hybrid",
        top_k=10,
        batch_size=4,
    )
    
    # Generate reports
    for fmt in ["json", "html", "md"]:
        reporter = get_reporter(fmt)
        reporter.generate(result, Path("./reports"))
    
    print(f"Run ID: {result.run_id}")
    print(result.retrieval_metrics)
    print(result.system_metrics)

asyncio.run(main())
```

### Comparison with Progress Bar

```python
import asyncio
from rag_eval.core import load_dataset
from rag_eval.core.runner import run_comparison
from rich.progress import Progress

async def main():
    dataset = load_dataset("squad", format="huggingface", split="validation")
    
    with Progress() as progress:
        results = await run_comparison(
            dataset=dataset,
            retriever_names=["dense", "sparse", "hybrid"],
            top_k=10,
            batch_size=4,
        )
    
    # Compare results
    for name, result in results.items():
        m = result.retrieval_metrics.to_dict()
        print(f"{name:10} Recall@5={m['recall@5']:.3f} MRR={m['mrr']:.3f} Latency={result.system_metrics.latency_ms:.0f}ms")

asyncio.run(main())
```

### Custom Batch Processing

```python
from rag_eval.core.runner import EvaluationRunner, EvaluationConfig

config = EvaluationConfig(
    dataset=dataset,
    retriever_name="dense",
    top_k=10,
    batch_size=8,
)

async with EvaluationRunner(config) as runner:
    # Run custom batch of queries
    queries = ["query 1", "query 2", "query 3"]
    results = await runner.run_batch(queries)
    
    for q, r in zip(queries, results):
        print(f"Q: {q}")
        print(f"  Results: {r.num_results}, Latency: {r.latency_ms:.1f}ms")
```
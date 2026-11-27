# rag_eval.core.metrics

Metric computations for retrieval, generation, and system performance.

## Classes

### `RetrievalMetrics`

Aggregated retrieval quality metrics.

```python
from rag_eval.core.metrics import RetrievalMetrics

metrics = RetrievalMetrics(
    recall_at_k={1: 0.35, 5: 0.72, 10: 0.85},
    precision_at_k={1: 0.35, 5: 0.14, 10: 0.085},
    mrr=0.58,
    ndcg_at_k={1: 0.35, 5: 0.62, 10: 0.63},
    map=0.51,
)

# Export
data = metrics.to_dict()
# {'mrr': 0.58, 'map': 0.51, 'recall@1': 0.35, 'recall@5': 0.72, ...}

# String representation
print(metrics)
# MRR=0.5800 | MAP=0.5100 | Recall@1=0.3500 | Recall@5=0.7200 | NDCG@1=0.3500 | NDCG@5=0.6200
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `recall_at_k` | `dict[int, float]` | Recall@K for various K |
| `precision_at_k` | `dict[int, float]` | Precision@K for various K |
| `mrr` | `float` | Mean Reciprocal Rank |
| `ndcg_at_k` | `dict[int, float]` | NDCG@K for various K |
| `map` | `float` | Mean Average Precision |

---

### `GenerationMetrics`

LLM-as-judge generation quality metrics.

```python
from rag_eval.core.metrics import GenerationMetrics

metrics = GenerationMetrics(
    faithfulness=0.85,
    answer_relevance=0.90,
    context_precision=0.78,
    context_recall=0.82,
    hallucination_rate=0.05,
)

data = metrics.to_dict()
# {'faithfulness': 0.85, 'answer_relevance': 0.90, ...}
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `faithfulness` | `float` | Answer grounded in context (0-1) |
| `answer_relevance` | `float` | Answer addresses question (0-1) |
| `context_precision` | `float` | Top contexts are relevant (0-1) |
| `context_recall` | `float` | Contexts cover needed info (0-1) |
| `hallucination_rate` | `float` | Unsupported claims rate (0-1) |

---

### `SystemMetrics`

System performance metrics.

```python
from rag_eval.core.metrics import SystemMetrics

metrics = SystemMetrics(
    latency_ms=145.2,
    latency_p50=120.0,
    latency_p95=310.5,
    latency_p99=450.1,
    throughput_qps=6.89,
    token_count=15000,
    estimated_cost_usd=0.045,
)

data = metrics.to_dict()
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `latency_ms` | `float` | Mean latency (ms) |
| `latency_p50` | `float` | Median latency (ms) |
| `latency_p95` | `float` | 95th percentile latency (ms) |
| `latency_p99` | `float` | 99th percentile latency (ms) |
| `throughput_qps` | `float` | Queries per second |
| `token_count` | `int` | Total tokens used |
| `estimated_cost_usd` | `float` | Estimated cost |

---

## Functions

### `dcg_at_k(relevances, k) -> float`

Discounted Cumulative Gain at K.

```python
from rag_eval.core.metrics import dcg_at_k

relevances = [1, 0, 1, 1, 0]  # Binary relevance scores
dcg = dcg_at_k(relevances, k=3)
# dcg = 1/log2(2) + 0/log2(3) + 1/log2(4) = 1 + 0 + 0.5 = 1.5
```

**Parameters:**
- `relevances`: List of relevance scores (0 or 1)
- `k`: Cutoff rank

**Returns:** DCG@K score

---

### `ndcg_at_k(relevances, k) -> float`

Normalized DCG at K.

```python
from rag_eval.core.metrics import ndcg_at_k

relevances = [1, 0, 1, 1, 0]
ndcg = ndcg_at_k(relevances, k=3)
# Normalizes by ideal DCG (sorted relevances)
```

**Parameters:**
- `relevances`: List of relevance scores
- `k`: Cutoff rank

**Returns:** NDCG@K score (0-1)

---

### `reciprocal_rank(ranks) -> float`

Mean Reciprocal Rank for a single query.

```python
from rag_eval.core.metrics import reciprocal_rank

ranks = [1, 3, 5]  # Positions of relevant docs
rr = reciprocal_rank(ranks)
# rr = 1/1 = 1.0 (first relevant at rank 1)

ranks = [2, 4]  # First relevant at rank 2
rr = reciprocal_rank(ranks)
# rr = 1/2 = 0.5
```

**Parameters:**
- `ranks`: List of ranks where relevant docs appear

**Returns:** Reciprocal rank (0-1)

---

### `average_precision(relevances) -> float`

Average Precision for a single query.

```python
from rag_eval.core.metrics import average_precision

relevances = [1, 0, 1, 1, 0]  # Binary relevance at each rank
ap = average_precision(relevances)
# AP = (1/1 + 2/3 + 3/4) / 3 = (1 + 0.667 + 0.75) / 3 = 0.806
```

**Parameters:**
- `relevances`: Binary relevance list

**Returns:** Average Precision (0-1)

---

### `compute_retrieval_metrics(results, dataset, k_values=None) -> RetrievalMetrics`

Compute all retrieval metrics across a dataset.

```python
from rag_eval.core.metrics import compute_retrieval_metrics
from rag_eval.core.retriever import RetrievalResult
from rag_eval.core.dataset import DatasetSample

results = [RetrievalResult(...), ...]  # One per query
dataset = [DatasetSample(...), ...]    # Ground truth

metrics = compute_retrieval_metrics(
    results=results,
    dataset=dataset,
    k_values=[1, 3, 5, 10, 20],
)

print(metrics.to_dict())
# {'recall@1': 0.35, 'recall@3': 0.58, 'recall@5': 0.72, 'recall@10': 0.85, 'recall@20': 0.92,
#  'precision@1': 0.35, 'precision@3': 0.19, 'precision@5': 0.14, 'precision@10': 0.085,
#  'mrr': 0.58, 'ndcg@1': 0.35, 'ndcg@3': 0.52, 'ndcg@5': 0.62, 'ndcg@10': 0.63,
#  'map': 0.51}
```

**Parameters:**
- `results`: List of `RetrievalResult` (one per query)
- `dataset`: List of `DatasetSample` with ground-truth `contexts`
- `k_values`: K values for @K metrics (default: [1, 3, 5, 10, 20])

**Returns:** `RetrievalMetrics` object

**Relevance Matching:** Retrieved doc is relevant if its content contains any ground-truth context (substring match).

---

### `compute_system_metrics(results) -> SystemMetrics`

Compute system performance metrics.

```python
from rag_eval.core.metrics import compute_system_metrics

metrics = compute_system_metrics(results)
print(metrics.to_dict())
# {'latency_ms': 145.2, 'latency_p50': 120.0, 'latency_p95': 310.5,
#  'latency_p99': 450.1, 'throughput_qps': 6.89}
```

**Parameters:**
- `results`: List of `RetrievalResult` with `latency_ms`

**Returns:** `SystemMetrics` object

---

### `compute_generation_metrics(results, dataset, llm_client=None) -> GenerationMetrics`

Compute LLM-as-judge generation metrics (async).

```python
from rag_eval.core.metrics import compute_generation_metrics

# Requires LLM client implementation
metrics = await compute_generation_metrics(
    results=results,
    dataset=dataset,
    llm_client=my_llm_client,
)
```

**Note:** Currently a placeholder - implement with your preferred LLM provider.

---

### `compute_all_metrics(results, dataset, k_values=None, include_generation=False, llm_client=None) -> dict`

Compute all available metrics.

```python
from rag_eval.core.metrics import compute_all_metrics

all_metrics = compute_all_metrics(
    results=results,
    dataset=dataset,
    k_values=[1, 5, 10],
    include_generation=False,  # Requires async LLM client
)

print(all_metrics)
# {
#   'retrieval': {...},
#   'system': {...},
# }
```

**Parameters:**
- `results`: List of `RetrievalResult`
- `dataset`: List of `DatasetSample`
- `k_values`: K values for @K metrics
- `include_generation`: Whether to compute generation metrics
- `llm_client`: LLM client for generation metrics

**Returns:** Dict with `retrieval`, `system`, and optionally `generation` keys.
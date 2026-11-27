# Metrics

RAG Eval Toolkit computes three categories of metrics: **Retrieval**, **Generation**, and **System**.

---

## Retrieval Metrics

Measure how well the retriever finds relevant documents.

### Recall@K

Fraction of ground-truth contexts retrieved in top-K.

```
Recall@K = |Retrieved_K ∩ GroundTruth| / |GroundTruth|
```

**Range:** 0.0 – 1.0  
**Higher is better**

### Precision@K

Fraction of retrieved documents that are relevant.

```
Precision@K = |Retrieved_K ∩ GroundTruth| / K
```

**Range:** 0.0 – 1.0  
**Higher is better**

### MRR (Mean Reciprocal Rank)

Average reciprocal rank of first relevant document.

```
MRR = (1/N) × Σ 1/rank_i
```

Where `rank_i` is the position of the first relevant document for query `i`.

**Range:** 0.0 – 1.0  
**Higher is better**

### NDCG@K (Normalized Discounted Cumulative Gain)

Position-aware ranking quality.

```
DCG@K = Σ rel_i / log2(i + 1)
NDCG@K = DCG@K / IDCG@K
```

Where `rel_i` is binary relevance (1 if relevant, 0 otherwise) at position `i`.

**Range:** 0.0 – 1.0  
**Higher is better**

### MAP (Mean Average Precision)

Average precision across all relevant documents.

```
AP = Σ (P@k × rel_k) / |Relevant|
MAP = (1/N) × Σ AP_i
```

**Range:** 0.0 – 1.0  
**Higher is better**

---

## Generation Metrics (LLM-as-Judge)

Measure quality of generated answers. Require LLM client.

### Faithfulness

Does the answer stay grounded in retrieved contexts?

```
Prompt: "Rate 0-1: Does the answer only use information from the context?"
```

**Range:** 0.0 – 1.0  
**Higher is better**

### Answer Relevance

Does the answer address the question?

```
Prompt: "Rate 0-1: How well does the answer address the question?"
```

**Range:** 0.0 – 1.0  
**Higher is better**

### Context Precision

Are the top-ranked retrieved contexts relevant?

```
Prompt: "For each context, rate 0-1 if it helps answer the question."
Context Precision = Mean(context_relevance_scores)
```

**Range:** 0.0 – 1.0  
**Higher is better**

### Context Recall

Does the retrieved set cover all information needed?

```
Prompt: "Does the retrieved context contain all info needed to answer?"
```

**Range:** 0.0 – 1.0  
**Higher is better**

### Hallucination Rate

Fraction of answers with unsupported claims.

```
Hallucination Rate = |Hallucinated Answers| / |Total Answers|
```

**Range:** 0.0 – 1.0  
**Lower is better**

---

## System Metrics

Measure runtime performance and cost.

### Latency

| Metric | Description |
|--------|-------------|
| `latency_ms` | Mean latency per query |
| `latency_p50` | Median (p50) latency |
| `latency_p95` | 95th percentile latency |
| `latency_p99` | 99th percentile latency |

**Unit:** milliseconds  
**Lower is better**

### Throughput

```
Throughput (QPS) = 1000 / Mean Latency (ms)
```

**Unit:** queries per second  
**Higher is better**

### Token Cost

| Metric | Description |
|--------|-------------|
| `token_count` | Total tokens (prompt + completion) |
| `estimated_cost_usd` | Estimated cost based on model pricing |

**Lower is better**

---

## Computing Metrics

### Programmatic API

```python
from rag_eval.core.metrics import (
    compute_retrieval_metrics,
    compute_system_metrics,
    compute_all_metrics,
)
from rag_eval.core.retriever import RetrievalResult
from rag_eval.core.dataset import DatasetSample

# Retrieval metrics
retrieval = compute_retrieval_metrics(results, dataset_samples, k_values=[1, 3, 5, 10])
print(retrieval.to_dict())
# {'recall@1': 0.45, 'recall@5': 0.72, 'mrr': 0.58, 'ndcg@10': 0.63, 'map': 0.51}

# System metrics
system = compute_system_metrics(results)
print(system.to_dict())
# {'latency_ms': 145.2, 'latency_p50': 120.0, 'latency_p95': 310.5, 'throughput_qps': 6.89}

# All metrics
all_metrics = compute_all_metrics(results, dataset_samples)
```

### Via CLI

```bash
# Default metrics
rag-eval run --dataset hotpotqa --retriever hybrid

# Custom metrics
rag-eval run --dataset squad --retriever dense \
  --metrics recall@5,recall@10,mrr,ndcg@10,faithfulness,answer_relevance

# With generation metrics (requires LLM config)
rag-eval run --dataset hotpotqa --retriever hybrid \
  --metrics recall@5,faithfulness,answer_relevance
```

### In Reports

All metrics appear in generated reports:

**JSON:**
```json
{
  "retrieval_metrics": {
    "recall@5": 0.72,
    "recall@10": 0.85,
    "mrr": 0.58,
    "ndcg@10": 0.63,
    "map": 0.51
  },
  "system_metrics": {
    "latency_ms": 145.2,
    "latency_p50": 120.0,
    "latency_p95": 310.5,
    "latency_p99": 450.1,
    "throughput_qps": 6.89
  }
}
```

**HTML:** Interactive Chart.js bar charts for Recall@K, Precision@K, NDCG@K

**Markdown:** Formatted tables for GitHub PR comments

---

## Ground Truth Format

Dataset samples must have `contexts` field with ground-truth relevant passages:

```json
{
  "id": "sample_1",
  "question": "What is RAG?",
  "answer": "Retrieval-Augmented Generation...",
  "contexts": [
    "RAG combines retrieval with generation...",
    "The retriever finds relevant documents...",
    "The generator uses retrieved context..."
  ]
}
```

### Relevance Matching

Retrieved document is "relevant" if its content **contains** any ground-truth context (substring match):

```python
relevance = [
    1 if any(gt in retrieved_content for gt in ground_truth_contexts)
    else 0
    for retrieved_content in retrieved_contents
]
```

For exact matching, preprocess contexts to be unique identifiers.

---

## Custom Metrics

Implement custom metric functions:

```python
from rag_eval.core.metrics import RetrievalMetrics

def my_custom_metric(results, dataset):
    # Your logic
    return 0.85

# Add to computation
metrics = compute_all_metrics(results, dataset)
metrics["custom"] = {"my_metric": my_custom_metric(results, dataset)}
```

---

## Thresholds for CI

Configure regression thresholds in `.env`:

```bash
CI_THRESHOLDS=recall@5:0.80,recall@10:0.85,mrr:0.60,latency_p95:500
```

CI reporter checks each threshold and exits with code 1 on failure:

```
❌ FAIL recall@5: 0.7500 (threshold: 0.8000)
✅ PASS recall@10: 0.8700 (threshold: 0.8500)
✅ PASS mrr: 0.6200 (threshold: 0.6000)
✅ PASS latency_p95: 420.0 (threshold: 500.0)

Overall: FAILED
::error title=RAG Eval Regression::recall@5=0.7500 < threshold 0.8000
```
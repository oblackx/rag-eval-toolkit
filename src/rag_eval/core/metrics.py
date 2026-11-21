"""Metrics computation for RAG evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from collections import defaultdict

import numpy as np

from rag_eval.core.retriever import RetrievedDoc, RetrievalResult
from rag_eval.core.dataset import DatasetSample


@dataclass
class RetrievalMetrics:
    """Retrieval quality metrics."""

    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    map: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        result = {
            "mrr": self.mrr,
            "map": self.map,
        }
        for k, v in self.recall_at_k.items():
            result[f"recall@{k}"] = v
        for k, v in self.precision_at_k.items():
            result[f"precision@{k}"] = v
        for k, v in self.ndcg_at_k.items():
            result[f"ndcg@{k}"] = v
        return result

    def __str__(self) -> str:
        parts = [f"MRR={self.mrr:.4f}", f"MAP={self.map:.4f}"]
        for k in sorted(self.recall_at_k.keys()):
            parts.append(f"Recall@{k}={self.recall_at_k[k]:.4f}")
        for k in sorted(self.ndcg_at_k.keys()):
            parts.append(f"NDCG@{k}={self.ndcg_at_k[k]:.4f}")
        return " | ".join(parts)


@dataclass
class GenerationMetrics:
    """Generation quality metrics (LLM-as-judge)."""

    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    hallucination_rate: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "hallucination_rate": self.hallucination_rate,
        }


@dataclass
class SystemMetrics:
    """System performance metrics."""

    latency_ms: float = 0.0
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0
    throughput_qps: float = 0.0
    token_count: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "latency_ms": self.latency_ms,
            "latency_p50": self.latency_p50,
            "latency_p95": self.latency_p95,
            "latency_p99": self.latency_p99,
            "throughput_qps": self.throughput_qps,
            "token_count": self.token_count,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


def dcg_at_k(relevances: list[float], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    relevances = np.asarray(relevances)[:k]
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return np.sum(relevances / discounts)


def ndcg_at_k(relevances: list[float], k: int) -> float:
    """Normalized DCG at K."""
    dcg = dcg_at_k(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal_relevances, k)
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(ranks: list[int]) -> float:
    """Mean Reciprocal Rank."""
    for i, rank in enumerate(ranks, 1):
        if rank > 0:
            return 1.0 / i
    return 0.0


def average_precision(relevances: list[int]) -> float:
    """Average Precision."""
    if not relevances:
        return 0.0
    relevant_count = 0
    precision_sum = 0.0
    for i, rel in enumerate(relevances, 1):
        if rel:
            relevant_count += 1
            precision_sum += relevant_count / i
    return precision_sum / sum(relevances) if sum(relevances) > 0 else 0.0


def compute_retrieval_metrics(
    results: list[RetrievalResult],
    dataset: list[DatasetSample],
    k_values: list[int] = None,
) -> RetrievalMetrics:
    """Compute retrieval metrics across a dataset.

    Args:
        results: List of RetrievalResult (one per query)
        dataset: Ground truth dataset samples
        k_values: K values for @K metrics

    Returns:
        Aggregated RetrievalMetrics
    """
    if k_values is None:
        k_values = [1, 3, 5, 10, 20]

    # Build ground truth lookup
    gt_contexts = {s.id: set(s.contexts) for s in dataset}

    all_recall = defaultdict(list)
    all_precision = defaultdict(list)
    all_mrr = []
    all_ndcg = defaultdict(list)
    all_ap = []

    for result in results:
        sample_id = result.metadata.get("sample_id", "")
        if sample_id not in gt_contexts:
            continue

        relevant_docs = gt_contexts[sample_id]
        retrieved_contents = [d.content for d in result.docs]

        # Binary relevance: 1 if retrieved doc matches any ground truth context
        relevance = [1 if any(gt in content for gt in relevant_docs) else 0 for content in retrieved_contents]

        # Recall@K
        for k in k_values:
            retrieved_k = set(retrieved_contents[:k])
            recall = len(retrieved_k & relevant_docs) / len(relevant_docs) if relevant_docs else 0.0
            all_recall[k].append(recall)

            # Precision@K
            precision = sum(relevance[:k]) / k if k > 0 else 0.0
            all_precision[k].append(precision)

            # NDCG@K
            all_ndcg[k].append(ndcg_at_k(relevance, k))

        # MRR
        first_relevant_rank = next((i + 1 for i, r in enumerate(relevance) if r), 0)
        all_mrr.append(1.0 / first_relevant_rank if first_relevant_rank > 0 else 0.0)

        # AP (for MAP)
        all_ap.append(average_precision(relevance))

    return RetrievalMetrics(
        recall_at_k={k: np.mean(v) for k, v in all_recall.items()},
        precision_at_k={k: np.mean(v) for k, v in all_precision.items()},
        mrr=np.mean(all_mrr) if all_mrr else 0.0,
        ndcg_at_k={k: np.mean(v) for k, v in all_ndcg.items()},
        map=np.mean(all_ap) if all_ap else 0.0,
    )


def compute_system_metrics(
    results: list[RetrievalResult],
) -> SystemMetrics:
    """Compute system performance metrics."""
    latencies = [r.latency_ms for r in results]

    return SystemMetrics(
        latency_ms=np.mean(latencies) if latencies else 0.0,
        latency_p50=np.percentile(latencies, 50) if latencies else 0.0,
        latency_p95=np.percentile(latencies, 95) if latencies else 0.0,
        latency_p99=np.percentile(latencies, 99) if latencies else 0.0,
        throughput_qps=1000.0 / np.mean(latencies) if latencies and np.mean(latencies) > 0 else 0.0,
    )


# Placeholder for LLM-as-judge metrics
async def compute_generation_metrics(
    results: list[RetrievalResult],
    dataset: list[DatasetSample],
    llm_client=None,
) -> GenerationMetrics:
    """Compute generation quality metrics using LLM-as-judge.

    This is a placeholder - implement with your preferred LLM provider.
    """
    # TODO: Implement with actual LLM calls
    return GenerationMetrics(
        faithfulness=0.0,
        answer_relevance=0.0,
        context_precision=0.0,
        context_recall=0.0,
        hallucination_rate=0.0,
    )


def compute_all_metrics(
    results: list[RetrievalResult],
    dataset: list[DatasetSample],
    k_values: list[int] = None,
    include_generation: bool = False,
    llm_client=None,
) -> dict[str, Any]:
    """Compute all available metrics.

    Returns:
        Dictionary with 'retrieval', 'generation', 'system' keys
    """
    retrieval = compute_retrieval_metrics(results, dataset, k_values)
    system = compute_system_metrics(results)

    metrics = {
        "retrieval": retrieval.to_dict(),
        "system": system.to_dict(),
    }

    if include_generation:
        # Generation metrics require async, so we skip in sync version
        pass

    return metrics
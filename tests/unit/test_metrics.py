"""Unit tests for metrics computation."""

import pytest
import numpy as np
from rag_eval.core.metrics import (
    dcg_at_k,
    ndcg_at_k,
    reciprocal_rank,
    average_precision,
    compute_retrieval_metrics,
    RetrievalMetrics,
)
from rag_eval.core.dataset import DatasetSample
from rag_eval.core.retriever import RetrievedDoc, RetrievalResult


class TestDCG:
    def test_dcg_basic(self):
        relevances = [3, 2, 3, 0, 1, 2]
        assert dcg_at_k(relevances, 3) > 0

    def test_dcg_empty(self):
        assert dcg_at_k([], 5) == 0.0

    def test_dcg_k_larger_than_list(self):
        relevances = [1, 0, 1]
        assert dcg_at_k(relevances, 10) == dcg_at_k(relevances, 3)


class TestNDCG:
    def test_ndcg_perfect(self):
        relevances = [3, 2, 1, 0]
        assert ndcg_at_k(relevances, 4) == 1.0

    def test_ndcg_zero(self):
        relevances = [0, 0, 0]
        assert ndcg_at_k(relevances, 3) == 0.0


class TestReciprocalRank:
    def test_rr_first_relevant(self):
        ranks = [1, 0, 0]
        assert reciprocal_rank(ranks) == 1.0

    def test_rr_second_relevant(self):
        ranks = [0, 1, 0]
        assert reciprocal_rank(ranks) == 0.5

    def test_rr_none_relevant(self):
        ranks = [0, 0, 0]
        assert reciprocal_rank(ranks) == 0.0


class TestAveragePrecision:
    def test_ap_all_relevant(self):
        relevances = [1, 1, 1]
        assert average_precision(relevances) == 1.0

    def test_ap_none_relevant(self):
        relevances = [0, 0, 0]
        assert average_precision(relevances) == 0.0

    def test_ap_partial(self):
        relevances = [1, 0, 1, 0, 1]
        ap = average_precision(relevances)
        assert 0 < ap < 1


class TestRetrievalMetrics:
    def test_compute_retrieval_metrics_perfect(self):
        """Test with perfect retrieval."""
        dataset = [
            DatasetSample(id="1", question="q1", answer="a1", contexts=["ctx1"]),
            DatasetSample(id="2", question="q2", answer="a2", contexts=["ctx2"]),
        ]

        results = [
            RetrievalResult(
                query="q1",
                docs=[RetrievedDoc(id="1", content="ctx1", score=0.9, rank=1)],
                retriever_name="test",
                latency_ms=10,
                metadata={"sample_id": "1"},
            ),
            RetrievalResult(
                query="q2",
                docs=[RetrievedDoc(id="2", content="ctx2", score=0.8, rank=1)],
                retriever_name="test",
                latency_ms=15,
                metadata={"sample_id": "2"},
            ),
        ]

        metrics = compute_retrieval_metrics(results, dataset, k_values=[1, 5])
        assert metrics.recall_at_k[1] == 1.0
        assert metrics.mrr == 1.0

    def test_compute_retrieval_metrics_partial(self):
        """Test with partial retrieval."""
        dataset = [
            DatasetSample(id="1", question="q1", answer="a1", contexts=["ctx1", "ctx2"]),
        ]

        results = [
            RetrievalResult(
                query="q1",
                docs=[
                    RetrievedDoc(id="1", content="ctx1", score=0.9, rank=1),
                    RetrievedDoc(id="3", content="irrelevant", score=0.5, rank=2),
                ],
                retriever_name="test",
                latency_ms=10,
                metadata={"sample_id": "1"},
            ),
        ]

        metrics = compute_retrieval_metrics(results, dataset, k_values=[1, 2])
        assert metrics.recall_at_k[1] == 0.5  # 1 of 2 relevant found at k=1
        assert metrics.recall_at_k[2] == 0.5  # Still 1 of 2 at k=2

    def test_metrics_to_dict(self):
        metrics = RetrievalMetrics(
            recall_at_k={1: 0.8, 5: 0.9},
            precision_at_k={1: 0.6, 5: 0.4},
            mrr=0.75,
            ndcg_at_k={5: 0.85},
            map=0.82,
        )
        d = metrics.to_dict()
        assert d["recall@1"] == 0.8
        assert d["mrr"] == 0.75
        assert d["map"] == 0.82


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
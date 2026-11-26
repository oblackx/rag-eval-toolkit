"""Core evaluation engine module."""

from rag_eval.core.dataset import Dataset, DatasetSample, load_dataset
from rag_eval.core.metrics import GenerationMetrics, RetrievalMetrics, compute_all_metrics
from rag_eval.core.retriever import BaseRetriever, RetrievalResult, RetrievedDoc
from rag_eval.core.runner import EvaluationConfig, EvaluationResult, EvaluationRunner

__all__ = [
    "BaseRetriever",
    "Dataset",
    "DatasetSample",
    "EvaluationConfig",
    "EvaluationResult",
    "EvaluationRunner",
    "GenerationMetrics",
    "RetrievalMetrics",
    "RetrievalResult",
    "RetrievedDoc",
    "compute_all_metrics",
    "load_dataset",
]

"""Core evaluation engine module."""

from rag_eval.core.dataset import Dataset, DatasetSample, load_dataset
from rag_eval.core.retriever import BaseRetriever, RetrievedDoc, RetrievalResult
from rag_eval.core.metrics import RetrievalMetrics, GenerationMetrics, compute_all_metrics
from rag_eval.core.runner import EvaluationRunner, EvaluationConfig, EvaluationResult

__all__ = [
    "Dataset",
    "DatasetSample",
    "load_dataset",
    "BaseRetriever",
    "RetrievedDoc",
    "RetrievalResult",
    "RetrievalMetrics",
    "GenerationMetrics",
    "compute_all_metrics",
    "EvaluationRunner",
    "EvaluationConfig",
    "EvaluationResult",
]
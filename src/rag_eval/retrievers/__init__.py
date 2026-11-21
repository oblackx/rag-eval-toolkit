"""Retriever implementations package."""

from rag_eval.retrievers.base import BaseRetriever
from rag_eval.retrievers.dense import DenseRetriever
from rag_eval.retrievers.sparse import SparseRetriever
from rag_eval.retrievers.hybrid import HybridRetriever
from rag_eval.retrievers.reranked import RerankedRetriever
from rag_eval.core.retriever import RetrieverRegistry

# Register all retrievers
RetrieverRegistry.register("dense")(DenseRetriever)
RetrieverRegistry.register("sparse")(SparseRetriever)
RetrieverRegistry.register("hybrid")(HybridRetriever)
RetrieverRegistry.register("reranked")(RerankedRetriever)

__all__ = [
    "BaseRetriever",
    "DenseRetriever",
    "SparseRetriever",
    "HybridRetriever",
    "RerankedRetriever",
]
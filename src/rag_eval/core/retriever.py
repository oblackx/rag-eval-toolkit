"""Base retriever interface and result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class RetrievedDoc:
    """A single retrieved document with score and metadata."""

    id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0

    def __lt__(self, other: RetrievedDoc) -> bool:
        return self.score > other.score  # Higher score = better


@dataclass
class RetrievalResult:
    """Result of a retrieval operation."""

    query: str
    docs: list[RetrievedDoc]
    retriever_name: str
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def top_k(self, k: int) -> RetrievalResult:
        """Return top-K results."""
        return RetrievalResult(
            query=self.query,
            docs=self.docs[:k],
            retriever_name=self.retriever_name,
            latency_ms=self.latency_ms,
            metadata=self.metadata.copy(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "retriever": self.retriever_name,
            "latency_ms": self.latency_ms,
            "num_results": len(self.docs),
            "results": [
                {
                    "rank": d.rank,
                    "id": d.id,
                    "content": d.content[:200] + "..." if len(d.content) > 200 else d.content,
                    "score": d.score,
                    "metadata": d.metadata,
                }
                for d in self.docs
            ],
        }


class BaseRetriever(ABC):
    """Abstract base class for all retrievers."""

    name: str = "base"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        """Retrieve top-K documents for a query.

        Args:
            query: The search query
            top_k: Number of documents to retrieve
            **kwargs: Retriever-specific options

        Returns:
            RetrievalResult with ranked documents
        """
        pass

    @abstractmethod
    async def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = 10,
        **kwargs,
    ) -> list[RetrievalResult]:
        """Retrieve for multiple queries efficiently.

        Args:
            queries: List of search queries
            top_k: Number of documents per query
            **kwargs: Retriever-specific options

        Returns:
            List of RetrievalResult (one per query)
        """
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        """Clean up resources (connections, etc.)."""
        pass

    def get_config_summary(self) -> dict[str, Any]:
        """Return a summary of retriever configuration."""
        return {
            "name": self.name,
            "type": self.__class__.__name__,
            "config": self.config,
        }


class RetrieverRegistry:
    """Registry for pluggable retrievers."""

    _retrievers: dict[str, type[BaseRetriever]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a retriever class."""

        def wrapper(retriever_class: type[BaseRetriever]):
            cls._retrievers[name] = retriever_class
            return retriever_class

        return wrapper

    @classmethod
    def get(cls, name: str) -> type[BaseRetriever]:
        """Get retriever class by name."""
        if name not in cls._retrievers:
            raise ValueError(
                f"Unknown retriever: {name}. Available: {list(cls._retrievers.keys())}"
            )
        return cls._retrievers[name]

    @classmethod
    def create(cls, name: str, config: dict[str, Any] | None = None) -> BaseRetriever:
        """Create retriever instance by name."""
        return cls.get(name)(config)

    @classmethod
    def list_available(cls) -> list[str]:
        """List all registered retriever names."""
        return list(cls._retrievers.keys())


def get_retriever(name: str, config: dict[str, Any] | None = None) -> BaseRetriever:
    """Factory function to create a retriever instance."""
    return RetrieverRegistry.create(name, config)
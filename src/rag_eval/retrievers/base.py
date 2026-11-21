"""Base retriever abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from rag_eval.core.retriever import BaseRetriever, RetrievalResult


class BaseVectorRetriever(BaseRetriever, ABC):
    """Base class for vector-based retrievers with common embedding logic."""

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(config)
        self._embedding_client = None
        self._pool = None

    @abstractmethod
    async def _embed_query(self, query: str) -> list[float]:
        """Generate embedding for a query."""
        pass

    @abstractmethod
    async def _search_vectors(
        self,
        query_embedding: list[float],
        top_k: int,
        **kwargs,
    ) -> RetrievalResult:
        """Search for similar vectors."""
        pass

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        import time

        start = time.perf_counter()
        query_embedding = await self._embed_query(query)
        result = await self._search_vectors(query_embedding, top_k, **kwargs)
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    async def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = 10,
        **kwargs,
    ) -> list[RetrievalResult]:
        import time

        start = time.perf_counter()
        embeddings = await asyncio.gather(*[self._embed_query(q) for q in queries])

        results = []
        for i, (query, embedding) in enumerate(zip(queries, embeddings)):
            result = await self._search_vectors(embedding, top_k, **kwargs)
            result.query = query
            results.append(result)

        elapsed = (time.perf_counter() - start) * 1000
        for r in results:
            r.latency_ms = elapsed / len(queries)

        return results

    async def close(self):
        """Close connections."""
        if self._pool:
            await self._pool.close()
        if self._embedding_client:
            await self._embedding_client.aclose()

import asyncio
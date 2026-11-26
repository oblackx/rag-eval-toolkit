"""Hybrid retriever using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import Any

from rag_eval.config import settings
from rag_eval.core.retriever import RetrievalResult, RetrievedDoc, get_retriever
from rag_eval.retrievers.base import BaseRetriever
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    results: list[RetrievalResult],
    k: int = 60,
) -> list[RetrievedDoc]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion.

    RRF Score = sum(1 / (k + rank_i)) for each retriever i
    where rank_i is the rank of the document in retriever i's results.

    Args:
        results: List of RetrievalResult from different retrievers
        k: RRF constant (default 60)

    Returns:
        Fused and re-ranked list of RetrievedDoc
    """
    # Collect all unique documents with their ranks per retriever
    doc_ranks: dict[str, dict[str, int]] = {}  # doc_id -> {retriever_name: rank}
    doc_content: dict[str, tuple[str, dict]] = {}  # doc_id -> (content, metadata)

    for result in results:
        for rank, doc in enumerate(result.docs, 1):
            if doc.id not in doc_ranks:
                doc_ranks[doc.id] = {}
                doc_content[doc.id] = (doc.content, doc.metadata)
            doc_ranks[doc.id][result.retriever_name] = rank

    # Compute RRF scores
    fused_docs = []
    for doc_id, ranks in doc_ranks.items():
        rrf_score = sum(1.0 / (k + rank) for rank in ranks.values())
        content, metadata = doc_content[doc_id]
        fused_docs.append(
            RetrievedDoc(
                id=doc_id,
                content=content,
                score=rrf_score,
                metadata=metadata,
                rank=0,  # Will be set after sorting
            )
        )

    # Sort by RRF score descending
    fused_docs.sort(key=lambda d: d.score, reverse=True)

    # Assign final ranks
    for rank, doc in enumerate(fused_docs, 1):
        doc.rank = rank

    return fused_docs


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining multiple retrievers via RRF."""

    name = "hybrid"

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(config)
        self.sub_retrievers = self.config.get(
            "retrievers", ["dense", "sparse"]
        )
        self.rrf_k = self.config.get("rrf_k", settings.retrieval.hybrid_rrf_k)
        self.sub_top_k = self.config.get("sub_top_k", 50)
        self._retriever_instances = {}

    async def initialize(self):
        """Initialize sub-retrievers."""
        for name in self.sub_retrievers:
            sub_config = self.config.get(f"{name}_config", {})
            self._retriever_instances[name] = get_retriever(name, sub_config)
            if hasattr(self._retriever_instances[name], "initialize"):
                await self._retriever_instances[name].initialize()

        logger.info(
            "HybridRetriever initialized",
            sub_retrievers=self.sub_retrievers,
            rrf_k=self.rrf_k,
        )

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        import time

        start = time.perf_counter()

        if not self._retriever_instances:
            await self.initialize()

        # Run all sub-retrievers in parallel
        tasks = [
            retriever.retrieve(query, top_k=self.sub_top_k, **kwargs)
            for retriever in self._retriever_instances.values()
        ]
        sub_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out exceptions
        valid_results = []
        for i, result in enumerate(sub_results):
            if isinstance(result, Exception):
                logger.warning(
                    "Sub-retriever failed",
                    retriever=self.sub_retrievers[i],
                    error=str(result),
                )
            else:
                valid_results.append(result)

        # Fuse results
        fused_docs = reciprocal_rank_fusion(valid_results, k=self.rrf_k)

        # Take top-K
        final_docs = fused_docs[:top_k]

        latency_ms = (time.perf_counter() - start) * 1000

        return RetrievalResult(
            query=query,
            docs=final_docs,
            retriever_name=self.name,
            latency_ms=latency_ms,
            metadata={
                "sub_retrievers": self.sub_retrievers,
                "rrf_k": self.rrf_k,
                "sub_results_count": {r.retriever_name: len(r.docs) for r in valid_results},
            },
        )

    async def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = 10,
        **kwargs,
    ) -> list[RetrievalResult]:
        import time

        start = time.perf_counter()
        results = []

        for query in queries:
            result = await self.retrieve(query, top_k, **kwargs)
            results.append(result)

        elapsed = (time.perf_counter() - start) * 1000
        for r in results:
            r.latency_ms = elapsed / len(queries)

        return results

    async def close(self):
        for retriever in self._retriever_instances.values():
            if hasattr(retriever, "close"):
                await retriever.close()

    def get_config_summary(self) -> dict[str, Any]:
        base = super().get_config_summary()
        base.update(
            {
                "sub_retrievers": self.sub_retrievers,
                "rrf_k": self.rrf_k,
                "sub_top_k": self.sub_top_k,
            }
        )
        return base

import asyncio

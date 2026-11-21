"""Cross-encoder reranker wrapper."""

from __future__ import annotations

from typing import Any, Optional

from rag_eval.config import settings
from rag_eval.core.retriever import RetrievalResult, RetrievedDoc, get_retriever
from rag_eval.retrievers.base import BaseRetriever
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class CrossEncoderClient:
    """Cross-encoder reranking client."""

    def __init__(self, config: dict[str, Any]):
        self.provider = config.get("provider", "sentence_transformers")
        self.model = config.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.base_url = config.get("base_url")
        self._model = None
        self._client = None

    async def initialize(self):
        if self.provider == "sentence_transformers":
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model, max_length=512)
            logger.info("Loaded cross-encoder model", model=self.model)

        elif self.provider == "ollama":
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self.base_url or "http://localhost:11434",
                timeout=60.0,
            )
            logger.info("Initialized Ollama reranker", model=self.model)

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Return relevance scores for query-document pairs."""
        if self.provider == "sentence_transformers":
            return await self._rerank_local(query, documents)
        elif self.provider == "ollama":
            return await self._rerank_ollama(query, documents)
        else:
            raise ValueError(f"Unknown reranker provider: {self.provider}")

    async def _rerank_local(self, query: str, documents: list[str]) -> list[float]:
        import asyncio

        loop = asyncio.get_event_loop()
        pairs = [[query, doc] for doc in documents]
        scores = await loop.run_in_executor(None, self._model.predict, pairs)
        return scores.tolist()

    async def _rerank_ollama(self, query: str, documents: list[str]) -> list[float]:
        # Use Ollama with a prompt for pairwise ranking
        scores = []
        for doc in documents:
            prompt = f"""Rate the relevance of this document to the query on a scale of 0-10.

Query: {query}

Document: {doc}

Score (0-10):"""
            response = await self._client.post(
                "/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
            )
            response.raise_for_status()
            data = response.json()
            try:
                score = float(data.get("response", "0").strip())
            except ValueError:
                score = 0.0
            scores.append(score / 10.0)  # Normalize to 0-1
        return scores

    async def close(self):
        if self._client:
            await self._client.aclose()


class RerankedRetriever(BaseRetriever):
    """Reranked retriever wrapping a base retriever with cross-encoder."""

    name = "reranked"

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(config)
        self.base_retriever_name = self.config.get("base_retriever", "hybrid")
        self.base_config = self.config.get("base_config", {})
        self.rerank_top_k = self.config.get("top_k", settings.retrieval.reranker_top_k)
        self.final_top_k = self.config.get("final_top_k", 10)
        self._base_retriever = None
        self._reranker: Optional[CrossEncoderClient] = None

    async def initialize(self):
        """Initialize base retriever and reranker."""
        self._base_retriever = get_retriever(self.base_retriever_name, self.base_config)
        if hasattr(self._base_retriever, "initialize"):
            await self._base_retriever.initialize()

        reranker_config = {
            "provider": settings.reranker.provider,
            "model": settings.reranker.model,
            "base_url": settings.reranker.base_url,
        }
        self._reranker = CrossEncoderClient(reranker_config)
        await self._reranker.initialize()

        logger.info(
            "RerankedRetriever initialized",
            base_retriever=self.base_retriever_name,
            reranker=settings.reranker.model,
            rerank_top_k=self.rerank_top_k,
        )

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        import time

        start = time.perf_counter()

        if not self._base_retriever:
            await self.initialize()

        # Retrieve more candidates from base retriever
        base_result = await self._base_retriever.retrieve(
            query, top_k=self.rerank_top_k, **kwargs
        )

        if not base_result.docs:
            return RetrievalResult(
                query=query,
                docs=[],
                retriever_name=self.name,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # Extract document contents for reranking
        doc_contents = [doc.content for doc in base_result.docs]

        # Rerank
        scores = await self._reranker.rerank(query, doc_contents)

        # Combine with original docs
        reranked_docs = []
        for doc, score in zip(base_result.docs, scores):
            reranked_docs.append(
                RetrievedDoc(
                    id=doc.id,
                    content=doc.content,
                    score=score,
                    metadata={**doc.metadata, "original_score": doc.score},
                    rank=0,
                )
            )

        # Sort by reranked score
        reranked_docs.sort(key=lambda d: d.score, reverse=True)

        # Assign ranks and take top-K
        for rank, doc in enumerate(reranked_docs[:top_k], 1):
            doc.rank = rank

        latency_ms = (time.perf_counter() - start) * 1000

        return RetrievalResult(
            query=query,
            docs=reranked_docs[:top_k],
            retriever_name=self.name,
            latency_ms=latency_ms,
            metadata={
                "base_retriever": self.base_retriever_name,
                "reranker": settings.reranker.model,
                "candidates": len(base_result.docs),
                "reranked": len(reranked_docs),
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
        if self._base_retriever and hasattr(self._base_retriever, "close"):
            await self._base_retriever.close()
        if self._reranker:
            await self._reranker.close()

    def get_config_summary(self) -> dict[str, Any]:
        base = super().get_config_summary()
        base.update(
            {
                "base_retriever": self.base_retriever_name,
                "reranker": settings.reranker.model,
                "rerank_top_k": self.rerank_top_k,
                "final_top_k": self.final_top_k,
            }
        )
        return base
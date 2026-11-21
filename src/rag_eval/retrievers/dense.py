"""Dense vector retriever using pgvector."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

from rag_eval.config import settings
from rag_eval.core.retriever import RetrievalResult, RetrievedDoc
from rag_eval.retrievers.base import BaseVectorRetriever
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

# Allowlist for SQL identifiers to prevent injection
_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_identifier(value: str, name: str) -> str:
    """Validate SQL identifier against allowlist pattern."""
    if not _IDENTIFIER_RE.match(value):
        raise ValueError(f"Invalid {name}: {value!r} (must match {_IDENTIFIER_RE.pattern})")
    return value


class EmbeddingClient:
    """Unified embedding client supporting multiple providers."""

    def __init__(self, config: dict[str, Any]):
        self.provider = config.get("provider", "sentence_transformers")
        self.model = config.get("model", "sentence-transformers/all-MiniLM-L6-v2")
        self.base_url = config.get("base_url")
        self.api_key = config.get("api_key")
        self.batch_size = config.get("batch_size", 32)
        self._client = None
        self._local_model = None

    async def initialize(self):
        """Initialize the embedding client."""
        if self.provider == "sentence_transformers":
            from sentence_transformers import SentenceTransformer

            self._local_model = SentenceTransformer(self.model)
            logger.info("Loaded local embedding model", model=self.model)

        elif self.provider == "ollama":
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self.base_url or "http://localhost:11434",
                timeout=60.0,
            )
            logger.info("Initialized Ollama embedding client", model=self.model)

        elif self.provider == "openai":
            import httpx

            self._client = httpx.AsyncClient(
                base_url="https://api.openai.com/v1",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=60.0,
            )
            logger.info("Initialized OpenAI embedding client", model=self.model)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        if self.provider == "sentence_transformers":
            return await self._embed_local(texts)
        if self.provider == "ollama":
            return await self._embed_ollama(texts)
        if self.provider == "openai":
            return await self._embed_openai(texts)
        raise ValueError(f"Unknown embedding provider: {self.provider}")

    async def _embed_local(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, self._local_model.encode, texts, {"normalize_embeddings": True}
        )
        return embeddings.tolist()

    async def _embed_ollama(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = await self._client.post(
                "/api/embed",
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            data = response.json()
            embeddings.extend(data.get("embeddings", []))
        return embeddings

    async def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = await self._client.post(
                "/embeddings",
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            data = response.json()
            embeddings.extend([item["embedding"] for item in data["data"]])
        return embeddings

    async def embed_single(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]

    async def close(self):
        if self._client:
            await self._client.aclose()


class DenseRetriever(BaseVectorRetriever):
    """Dense vector retriever using PostgreSQL + pgvector."""

    name = "dense"

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(config)
        self.table_name = _validate_identifier(config.get("table", "documents"), "table_name")
        self.embedding_column = _validate_identifier(config.get("embedding_column", "embedding"), "embedding_column")
        self.content_column = _validate_identifier(config.get("content_column", "content"), "content_column")
        self.id_column = _validate_identifier(config.get("id_column", "id"), "id_column")
        self.metadata_column = _validate_identifier(config.get("metadata_column", "metadata"), "metadata_column")
        self._embedding_client: EmbeddingClient | None = None
        self._pool: asyncpg.Pool | None = None

    async def initialize(self):
        """Initialize database pool and embedding client."""
        db_config = settings.database

        self._pool = await asyncpg.create_pool(
            db_config.url,
            min_size=2,
            max_size=db_config.pool_size,
            command_timeout=60,
        )

        # Register pgvector
        async with self._pool.acquire() as conn:
            await register_vector(conn)

        # Initialize embedding client
        emb_config = {
            "provider": settings.embedding.provider,
            "model": settings.embedding.model,
            "base_url": settings.embedding.base_url,
            "api_key": settings.embedding.api_key,
            "batch_size": settings.embedding.batch_size,
        }
        self._embedding_client = EmbeddingClient(emb_config)
        await self._embedding_client.initialize()

        logger.info("DenseRetriever initialized", table=self.table_name)

    async def _embed_query(self, query: str) -> list[float]:
        return await self._embedding_client.embed_single(query)

    async def _search_vectors(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        if not self._pool:
            await self.initialize()

        # Build query with optional filters
        filter_clause = ""
        params = [query_embedding, top_k]

        if kwargs.get("filter"):
            filter_conditions = []
            for key, value in kwargs["filter"].items():
                filter_conditions.append(f"{self.metadata_column}->>'{key}' = ${len(params) + 1}")
                params.append(value)
            if filter_conditions:
                filter_clause = "WHERE " + " AND ".join(filter_conditions)

        query = (
            "SELECT "  # nosec B608
            f"{self.id_column}, "
            f"{self.content_column}, "
            f"{self.metadata_column}, "
            f"1 - ({self.embedding_column} <=> $1) AS similarity "
            f"FROM {self.table_name} "
            f"{filter_clause} "
            f"ORDER BY {self.embedding_column} <=> $1 "
            f"LIMIT $2"
        )

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        docs = []
        for rank, row in enumerate(rows, 1):
            metadata = row[self.metadata_column] or {}
            if isinstance(metadata, str):
                metadata = json.loads(metadata)

            docs.append(
                RetrievedDoc(
                    id=str(row[self.id_column]),
                    content=row[self.content_column],
                    score=float(row["similarity"]),
                    metadata=metadata,
                    rank=rank,
                )
            )

        return RetrievalResult(
            query="",  # Will be set by caller
            docs=docs,
            retriever_name=self.name,
            latency_ms=0.0,  # Will be set by caller
        )

    async def close(self):
        if self._pool:
            await self._pool.close()
        if self._embedding_client:
            await self._embedding_client.close()

    def get_config_summary(self) -> dict[str, Any]:
        base = super().get_config_summary()
        base.update(
            {
                "table": self.table_name,
                "embedding_column": self.embedding_column,
                "provider": settings.embedding.provider,
                "model": settings.embedding.model,
            }
        )
        return base

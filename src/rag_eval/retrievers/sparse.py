"""Sparse BM25 retriever using PostgreSQL tsvector."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import asyncpg

from rag_eval.config import settings
from rag_eval.core.retriever import RetrievalResult, RetrievedDoc
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class SparseRetriever:
    """BM25 retriever using PostgreSQL full-text search."""

    name = "sparse"

    def __init__(self, config: dict[str, Any] = None):
        self.config = config or {}
        self.table_name = self.config.get("table", "documents")
        self.content_column = self.config.get("content_column", "content")
        self.tsvector_column = self.config.get("tsvector_column", "tsv")
        self.id_column = self.config.get("id_column", "id")
        self.metadata_column = self.config.get("metadata_column", "metadata")
        self.language = self.config.get("language", "english")
        self._pool: Optional[asyncpg.Pool] = None

    async def initialize(self):
        """Initialize database pool."""
        db_config = settings.database

        self._pool = await asyncpg.create_pool(
            db_config.url,
            min_size=2,
            max_size=db_config.pool_size,
            command_timeout=60,
        )
        logger.info("SparseRetriever initialized", table=self.table_name)

    def _to_tsquery(self, query: str) -> str:
        """Convert natural language query to tsquery format."""
        # Split on whitespace, escape special chars, join with &
        terms = query.strip().split()
        escaped = [term.replace("'", "''") for term in terms]
        return " & ".join(escaped)

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        **kwargs,
    ) -> RetrievalResult:
        import time

        start = time.perf_counter()

        if not self._pool:
            await self.initialize()

        tsquery = self._to_tsquery(query)

        # Build query with optional filters
        filter_clause = ""
        params = [tsquery, top_k]

        if "filter" in kwargs and kwargs["filter"]:
            filter_conditions = []
            for key, value in kwargs["filter"].items():
                filter_conditions.append(f"{self.metadata_column}->>'{key}' = ${len(params) + 1}")
                params.append(value)
            if filter_conditions:
                filter_clause = "WHERE " + " AND ".join(filter_conditions)

        query_sql = f"""
            SELECT
                {self.id_column},
                {self.content_column},
                {self.metadata_column},
                ts_rank_cd({self.tsvector_column}, $1) AS bm25_score
            FROM {self.table_name}
            {filter_clause}
              AND {self.tsvector_column} @@ $1
            ORDER BY bm25_score DESC
            LIMIT $2
        """

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query_sql, *params)

        docs = []
        for rank, row in enumerate(rows, 1):
            metadata = row[self.metadata_column] or {}
            if isinstance(metadata, str):
                metadata = json.loads(metadata)

            docs.append(
                RetrievedDoc(
                    id=str(row[self.id_column]),
                    content=row[self.content_column],
                    score=float(row["bm25_score"]),
                    metadata=metadata,
                    rank=rank,
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000

        return RetrievalResult(
            query=query,
            docs=docs,
            retriever_name=self.name,
            latency_ms=latency_ms,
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
        if self._pool:
            await self._pool.close()

    def get_config_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": "SparseRetriever",
            "table": self.table_name,
            "tsvector_column": self.tsvector_column,
            "language": self.language,
        }
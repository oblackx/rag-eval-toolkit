"""Testcontainers PostgreSQL fixture for integration tests."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import asyncpg
import pytest
from testcontainers.postgres import PostgresContainer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def postgres_container() -> Generator[PostgresContainer, None, None]:
    """Start a PostgreSQL container with pgvector."""
    container = PostgresContainer(
        image="pgvector/pgvector:pg16",
        username="postgres",
        password="postgres",
        dbname="rag_eval",
        port=5432,
    )
    container.start()
    yield container
    container.stop()


@pytest.fixture(scope="session")
def database_url(postgres_container: PostgresContainer) -> str:
    """Get database URL from container."""
    return postgres_container.get_connection_url()


@pytest.fixture(scope="session")
async def db_pool(
    database_url: str,
) -> AsyncGenerator[asyncpg.Pool, None]:
    """Create database connection pool."""
    pool = await asyncpg.create_pool(
        database_url,
        min_size=2,
        max_size=10,
        command_timeout=60,
    )
    # Initialize schema
    async with pool.acquire() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id BIGSERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding VECTOR(384),
                metadata JSONB DEFAULT '{}',
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS documents_embedding_idx
            ON documents USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """)
        await conn.execute("""
            ALTER TABLE documents ADD COLUMN IF NOT EXISTS tsv TSVECTOR
            GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS documents_tsv_idx
            ON documents USING GIN (tsv)
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS documents_metadata_idx
            ON documents USING GIN (metadata)
        """)
    yield pool
    await pool.close()


@pytest.fixture(autouse=True)
async def clean_database(db_pool: asyncpg.Pool) -> AsyncGenerator[None, None]:
    """Clean database before each test."""
    async with db_pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE documents RESTART IDENTITY CASCADE")
    yield
    async with db_pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE documents RESTART IDENTITY CASCADE")


@pytest.fixture
async def sample_documents(db_pool: asyncpg.Pool) -> list[dict]:
    """Insert sample documents for testing."""
    docs = [
        {
            "content": "The quick brown fox jumps over the lazy dog",
            "embedding": [0.1] * 384,
            "metadata": {"source": "test", "category": "animals"},
        },
        {
            "content": "A quick brown dog chases a lazy fox",
            "embedding": [0.2] * 384,
            "metadata": {"source": "test", "category": "animals"},
        },
        {
            "content": "Machine learning is a subset of artificial intelligence",
            "embedding": [0.3] * 384,
            "metadata": {"source": "test", "category": "technology"},
        },
        {
            "content": "Deep learning uses neural networks with many layers",
            "embedding": [0.4] * 384,
            "metadata": {"source": "test", "category": "technology"},
        },
        {
            "content": "Natural language processing enables computers to understand text",
            "embedding": [0.5] * 384,
            "metadata": {"source": "test", "category": "technology"},
        },
    ]
    async with db_pool.acquire() as conn:
        for doc in docs:
            await conn.execute(
                """
                INSERT INTO documents (content, embedding, metadata)
                VALUES ($1, $2, $3)
                """,
                doc["content"],
                doc["embedding"],
                doc["metadata"],
            )
    return docs

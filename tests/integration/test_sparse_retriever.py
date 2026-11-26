"""Integration tests for SparseRetriever."""

from __future__ import annotations

import pytest

from rag_eval.retrievers.sparse import SparseRetriever


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sparse_retriever_initialization(db_pool):
    """Test SparseRetriever initializes correctly."""
    config = {
        "table": "documents",
        "content_column": "content",
        "tsvector_column": "tsv",
        "id_column": "id",
        "metadata_column": "metadata",
        "language": "english",
    }

    retriever = SparseRetriever(config)

    assert retriever.name == "sparse"
    assert retriever.table_name == "documents"
    assert retriever.content_column == "content"
    assert retriever.tsvector_column == "tsv"
    assert retriever.language == "english"

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sparse_retriever_retrieve(db_pool, sample_documents):
    """Test SparseRetriever retrieves documents using BM25."""
    config = {
        "table": "documents",
        "content_column": "content",
        "tsvector_column": "tsv",
        "id_column": "id",
        "metadata_column": "metadata",
        "language": "english",
    }

    retriever = SparseRetriever(config)
    await retriever.initialize()

    # Search for "quick brown" - should match both fox and dog documents
    result = await retriever.retrieve("quick brown", top_k=5)

    assert result is not None
    assert result.retriever_name == "sparse"
    assert len(result.docs) > 0
    assert result.latency_ms >= 0

    # Results should be ranked by BM25 score
    for i in range(len(result.docs) - 1):
        assert result.docs[i].score >= result.docs[i + 1].score

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sparse_retriever_with_filter(db_pool, sample_documents):
    """Test SparseRetriever with metadata filter."""
    config = {
        "table": "documents",
        "content_column": "content",
        "tsvector_column": "tsv",
        "id_column": "id",
        "metadata_column": "metadata",
        "language": "english",
    }

    retriever = SparseRetriever(config)
    await retriever.initialize()

    # Filter by category=technology
    result = await retriever.retrieve("learning", top_k=5, filter={"category": "technology"})

    assert result is not None
    # All results should have category=technology
    for doc in result.docs:
        assert doc.metadata.get("category") == "technology"

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sparse_retriever_empty_query(db_pool):
    """Test SparseRetriever with empty query."""
    config = {
        "table": "documents",
        "content_column": "content",
        "tsvector_column": "tsv",
        "id_column": "id",
        "metadata_column": "metadata",
    }

    retriever = SparseRetriever(config)
    await retriever.initialize()

    result = await retriever.retrieve("", top_k=5)

    assert result is not None
    assert len(result.docs) == 0

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sparse_retriever_batch(db_pool, sample_documents):
    """Test SparseRetriever batch retrieval."""
    config = {
        "table": "documents",
        "content_column": "content",
        "tsvector_column": "tsv",
        "id_column": "id",
        "metadata_column": "metadata",
    }

    retriever = SparseRetriever(config)
    await retriever.initialize()

    queries = ["quick brown", "machine learning", "neural networks"]
    expected_results = 3
    results = await retriever.retrieve_batch(queries, top_k=expected_results)

    assert len(results) == expected_results
    for result in results:
        assert result.retriever_name == "sparse"
        assert result.latency_ms >= 0

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sparse_retriever_config_summary(db_pool):
    """Test SparseRetriever config summary."""
    config = {
        "table": "documents",
        "content_column": "content",
        "tsvector_column": "tsv",
        "id_column": "id",
        "metadata_column": "metadata",
    }

    retriever = SparseRetriever(config)
    summary = retriever.get_config_summary()

    assert summary["name"] == "sparse"
    assert summary["type"] == "SparseRetriever"
    assert summary["table"] == "documents"
    assert summary["tsvector_column"] == "tsv"
    assert summary["language"] == "english"

    await retriever.close()

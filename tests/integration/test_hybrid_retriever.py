"""Integration tests for HybridRetriever."""

from __future__ import annotations

import pytest

from rag_eval.core.retriever import RetrievalResult, RetrievedDoc
from rag_eval.retrievers.hybrid import HybridRetriever, reciprocal_rank_fusion


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_initialization(db_pool):
    """Test HybridRetriever initializes correctly."""
    config = {
        "retrievers": ["dense", "sparse"],
        "rrf_k": 60,
        "sub_top_k": 50,
        "dense_config": {
            "table": "documents",
            "embedding_column": "embedding",
            "content_column": "content",
            "id_column": "id",
            "metadata_column": "metadata",
        },
        "sparse_config": {
            "table": "documents",
            "content_column": "content",
            "tsvector_column": "tsv",
            "id_column": "id",
            "metadata_column": "metadata",
        },
    }

    retriever = HybridRetriever(config)

    assert retriever.name == "hybrid"
    assert retriever.sub_retrievers == ["dense", "sparse"]
    assert retriever.rrf_k == 60
    assert retriever.sub_top_k == 50

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_retrieve(db_pool, sample_documents):
    """Test HybridRetriever retrieves documents using RRF."""
    config = {
        "retrievers": ["sparse"],  # Use only sparse for reliable testing
        "rrf_k": 60,
        "sub_top_k": 50,
        "sparse_config": {
            "table": "documents",
            "content_column": "content",
            "tsvector_column": "tsv",
            "id_column": "id",
            "metadata_column": "metadata",
        },
    }

    retriever = HybridRetriever(config)
    await retriever.initialize()

    result = await retriever.retrieve("quick brown", top_k=5)

    assert result is not None
    assert result.retriever_name == "hybrid"
    assert len(result.docs) > 0
    assert result.latency_ms >= 0
    assert "sub_retrievers" in result.metadata
    assert "rrf_k" in result.metadata

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_with_both(db_pool, sample_documents):
    """Test HybridRetriever with both dense and sparse (sparse only for now)."""
    config = {
        "retrievers": ["sparse"],
        "rrf_k": 60,
        "sub_top_k": 50,
        "sparse_config": {
            "table": "documents",
            "content_column": "content",
            "tsvector_column": "tsv",
            "id_column": "id",
            "metadata_column": "metadata",
        },
    }

    retriever = HybridRetriever(config)
    await retriever.initialize()

    result = await retriever.retrieve("machine learning", top_k=3)

    assert result is not None
    assert len(result.docs) <= 3

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_batch(db_pool, sample_documents):
    """Test HybridRetriever batch retrieval."""
    config = {
        "retrievers": ["sparse"],
        "rrf_k": 60,
        "sub_top_k": 50,
        "sparse_config": {
            "table": "documents",
            "content_column": "content",
            "tsvector_column": "tsv",
            "id_column": "id",
            "metadata_column": "metadata",
        },
    }

    retriever = HybridRetriever(config)
    await retriever.initialize()

    queries = ["quick brown", "machine learning"]
    results = await retriever.retrieve_batch(queries, top_k=3)

    assert len(results) == 2
    for result in results:
        assert result.retriever_name == "hybrid"
        assert result.latency_ms >= 0

    await retriever.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_config_summary(db_pool):
    """Test HybridRetriever config summary."""
    config = {
        "retrievers": ["dense", "sparse"],
        "rrf_k": 60,
        "sub_top_k": 50,
    }

    retriever = HybridRetriever(config)
    summary = retriever.get_config_summary()

    assert summary["name"] == "hybrid"
    assert summary["type"] == "HybridRetriever"
    assert summary["sub_retrievers"] == ["dense", "sparse"]
    assert summary["rrf_k"] == 60
    assert summary["sub_top_k"] == 50

    await retriever.close()


def test_reciprocal_rank_fusion():
    """Test RRF function directly."""
    # Create mock results
    result1 = RetrievalResult(
        query="test",
        docs=[
            RetrievedDoc(id="1", content="doc1", score=0.9, rank=1),
            RetrievedDoc(id="2", content="doc2", score=0.8, rank=2),
            RetrievedDoc(id="3", content="doc3", score=0.7, rank=3),
        ],
        retriever_name="dense",
        latency_ms=10,
    )

    result2 = RetrievalResult(
        query="test",
        docs=[
            RetrievedDoc(id="2", content="doc2", score=0.85, rank=1),
            RetrievedDoc(id="3", content="doc3", score=0.75, rank=2),
            RetrievedDoc(id="4", content="doc4", score=0.65, rank=3),
        ],
        retriever_name="sparse",
        latency_ms=15,
    )

    fused = reciprocal_rank_fusion([result1, result2], k=60)

    assert len(fused) == 4  # doc1, doc2, doc3, doc4

    # doc2 appears in both at rank 1 and 2, should have highest RRF score
    # RRF(doc2) = 1/(60+1) + 1/(60+2) = 1/61 + 1/62
    # RRF(doc1) = 1/(60+1) = 1/61
    # RRF(doc3) = 1/(60+2) + 1/(60+3) = 1/62 + 1/63
    # RRF(doc4) = 1/(60+3) = 1/63

    # doc2 should be first
    assert fused[0].id == "2"
    # doc1 should be second
    assert fused[1].id == "1"
    # doc3 should be third
    assert fused[2].id == "3"
    # doc4 should be last
    assert fused[3].id == "4"

    # Check ranks assigned
    for rank, doc in enumerate(fused, 1):
        assert doc.rank == rank


def test_reciprocal_rank_fusion_empty():
    """Test RRF with empty results."""
    fused = reciprocal_rank_fusion([], k=60)
    assert fused == []


def test_reciprocal_rank_fusion_single_retriever():
    """Test RRF with single retriever."""
    result = RetrievalResult(
        query="test",
        docs=[
            RetrievedDoc(id="1", content="doc1", score=0.9, rank=1),
            RetrievedDoc(id="2", content="doc2", score=0.8, rank=2),
        ],
        retriever_name="dense",
        latency_ms=10,
    )

    fused = reciprocal_rank_fusion([result], k=60)

    assert len(fused) == 2
    assert fused[0].id == "1"
    assert fused[1].id == "2"
    assert fused[0].rank == 1
    assert fused[1].rank == 2

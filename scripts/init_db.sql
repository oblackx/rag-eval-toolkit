-- Database initialization script for RAG Eval Toolkit
-- Creates tables, indexes, and enables pgvector

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Documents table for dense retrieval
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(384),  -- Adjust dimension based on embedding model
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create HNSW index for fast vector search
CREATE INDEX IF NOT EXISTS documents_embedding_idx
ON documents USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Full-text search column for BM25
ALTER TABLE documents ADD COLUMN IF NOT EXISTS tsv TSVECTOR
GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

-- GIN index for full-text search
CREATE INDEX IF NOT EXISTS documents_tsv_idx
ON documents USING GIN (tsv);

-- Metadata GIN index for filtering
CREATE INDEX IF NOT EXISTS documents_metadata_idx
ON documents USING GIN (metadata);

-- Evaluation runs table
CREATE TABLE IF NOT EXISTS evaluation_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id VARCHAR(64) UNIQUE NOT NULL,
    retriever_name VARCHAR(64) NOT NULL,
    dataset_name VARCHAR(128) NOT NULL,
    config JSONB NOT NULL,
    retrieval_metrics JSONB,
    system_metrics JSONB,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Query results table (for drill-down analysis)
CREATE TABLE IF NOT EXISTS query_results (
    id BIGSERIAL PRIMARY KEY,
    run_id VARCHAR(64) REFERENCES evaluation_runs(run_id),
    sample_id VARCHAR(128) NOT NULL,
    query TEXT NOT NULL,
    retrieved_docs JSONB NOT NULL,
    latency_ms DOUBLE PRECISION,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes
CREATE INDEX IF NOT EXISTS evaluation_runs_retriever_idx ON evaluation_runs(retriever_name);
CREATE INDEX IF NOT EXISTS evaluation_runs_dataset_idx ON evaluation_runs(dataset_name);
CREATE INDEX IF NOT EXISTS evaluation_runs_created_idx ON evaluation_runs(created_at);
CREATE INDEX IF NOT EXISTS query_results_run_idx ON query_results(run_id);

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO postgres;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO postgres;
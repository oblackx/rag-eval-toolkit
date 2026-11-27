# Configuration

RAG Eval Toolkit uses Pydantic Settings for configuration, supporting environment variables, `.env` files, and CLI overrides.

## Configuration Sources (Priority Order)

1. **CLI arguments** (highest priority)
2. **Environment variables**
3. **`.env` file** in project root
4. **Default values** (lowest priority)

## Environment Variables

### Database

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/rag_eval` | PostgreSQL connection string |

### Embedding Provider

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_PROVIDER` | `sentence_transformers` | One of: `sentence_transformers`, `ollama`, `openai` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size for embedding requests |

### Reranker

| Variable | Default | Description |
|----------|---------|-------------|
| `RERANKER_PROVIDER` | `sentence_transformers` | One of: `sentence_transformers`, `ollama` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |

### LLM (for Generation Metrics)

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | — | One of: `ollama`, `openai`, `anthropic` |
| `LLM_MODEL` | — | Model name |
| `LLM_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |

### Retrieval Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_TOP_K` | `10` | Default top-K for retrieval |
| `HYBRID_RRF_K` | `60` | RRF constant for hybrid retriever |
| `RERANKER_TOP_K` | `50` | Candidates to rerank |

### Evaluation Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_METRICS` | `recall@5,recall@10,mrr,ndcg@10,faithfulness,answer_relevance` | Default metrics to compute |
| `CI_THRESHOLDS` | `recall@5:0.80,recall@10:0.85,mrr:0.60` | CI regression thresholds |

### Observability

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `INFO` | Log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LOG_FORMAT` | `json` | Log format: `json` or `text` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4317` | OpenTelemetry endpoint |
| `OTEL_SERVICE_NAME` | `rag-eval-toolkit` | Service name for tracing |

### Output

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_OUTPUT_DIR` | `./reports` | Default output directory |
| `DEFAULT_REPORT_FORMATS` | `json,html,md` | Default report formats |

## Configuration File (`.env`)

Create a `.env` file in your project root:

```bash
# Database
DATABASE_URL=postgresql://user:pass@host:5432/dbname

# Embeddings (local, no API key)
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Or use Ollama
# EMBEDDING_PROVIDER=ollama
# OLLAMA_BASE_URL=http://localhost:11434
# EMBEDDING_MODEL=nomic-embed-text

# Or use OpenAI
# EMBEDDING_PROVIDER=openai
# OPENAI_API_KEY=sk-...
# EMBEDDING_MODEL=text-embedding-3-small

# Reranker
RERANKER_PROVIDER=sentence_transformers
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

# LLM for generation metrics
# LLM_PROVIDER=ollama
# LLM_MODEL=llama3.1:8b

# Retrieval
DEFAULT_TOP_K=10
HYBRID_RRF_K=60
RERANKER_TOP_K=50

# Evaluation
DEFAULT_METRICS=recall@5,recall@10,mrr,ndcg@10
CI_THRESHOLDS=recall@5:0.80,recall@10:0.85,mrr:0.60

# Observability
LOG_LEVEL=INFO
LOG_FORMAT=json

# Output
DEFAULT_OUTPUT_DIR=./reports
DEFAULT_REPORT_FORMATS=json,html,md
```

## CLI Configuration Commands

```bash
# Initialize config file
rag-eval config init

# Show current config
rag-eval config show

# Set database URL
rag-eval config set-db postgresql://user:pass@host:5432/dbname

# Set any setting
rag-eval config set EMBEDDING_PROVIDER ollama
rag-eval config set EMBEDDING_MODEL nomic-embed-text
```

## Retriever-Specific Configuration

### Dense Retriever

```python
config = {
    "table": "documents",
    "embedding_column": "embedding",
    "content_column": "content",
    "id_column": "id",
    "metadata_column": "metadata",
}
```

### Sparse Retriever

```python
config = {
    "table": "documents",
    "content_column": "content",
    "tsvector_column": "tsv",
    "id_column": "id",
    "metadata_column": "metadata",
    "language": "english",
}
```

### Hybrid Retriever

```python
config = {
    "retrievers": ["dense", "sparse"],
    "rrf_k": 60,
    "sub_top_k": 50,
    "dense_config": {...},
    "sparse_config": {...},
}
```

### Reranked Retriever

```python
config = {
    "base_retriever": "hybrid",
    "base_config": {...},
    "top_k": 50,
    "final_top_k": 10,
}
```

## Advanced: Custom Settings Class

```python
from rag_eval.config import Settings

settings = Settings(
    database__url="postgresql://...",
    embedding__provider="openai",
    embedding__model="text-embedding-3-large",
    retrieval__default_top_k=20,
)
```
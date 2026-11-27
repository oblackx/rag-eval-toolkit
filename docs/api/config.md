# rag_eval.config

Configuration management using Pydantic Settings.

## Classes

### `Settings`

Main configuration class. Reads from environment variables and `.env` file.

```python
from rag_eval.config import Settings, settings

# Global instance (auto-loaded)
print(settings.database.url)

# Custom instance
custom = Settings(
    database__url="postgresql://user:pass@host:5432/db",
    embedding__provider="openai",
)
```

#### Fields

| Field | Type | Default | Env Variable |
|-------|------|---------|--------------|
| `database` | `DatabaseSettings` | — | `DATABASE_URL` |
| `embedding` | `EmbeddingSettings` | — | `EMBEDDING_*` |
| `reranker` | `RerankerSettings` | — | `RERANKER_*` |
| `llm` | `LLMSettings` | — | `LLM_*` |
| `retrieval` | `RetrievalSettings` | — | `DEFAULT_TOP_K`, etc. |
| `evaluation` | `EvaluationSettings` | — | `DEFAULT_METRICS`, `CI_THRESHOLDS` |
| `observability` | `ObservabilitySettings` | — | `LOG_LEVEL`, `OTEL_*` |
| `output` | `OutputSettings` | — | `DEFAULT_OUTPUT_DIR`, etc. |

### `DatabaseSettings`

```python
class DatabaseSettings(BaseSettings):
    url: str = "postgresql://postgres:postgres@localhost:5432/rag_eval"
    pool_size: int = 10
```

### `EmbeddingSettings`

```python
class EmbeddingSettings(BaseSettings):
    provider: Literal["sentence_transformers", "ollama", "openai"] = "sentence_transformers"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    base_url: str | None = None
    api_key: str | None = None
    batch_size: int = 32
```

### `RerankerSettings`

```python
class RerankerSettings(BaseSettings):
    provider: Literal["sentence_transformers", "ollama"] = "sentence_transformers"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    base_url: str | None = None
```

### `LLMSettings`

```python
class LLMSettings(BaseSettings):
    provider: Literal["ollama", "openai", "anthropic"] | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
```

### `RetrievalSettings`

```python
class RetrievalSettings(BaseSettings):
    default_top_k: int = 10
    hybrid_rrf_k: int = 60
    reranker_top_k: int = 50
```

### `EvaluationSettings`

```python
class EvaluationSettings(BaseSettings):
    default_metrics: str = "recall@5,recall@10,mrr,ndcg@10,faithfulness,answer_relevance"
    ci_thresholds: str = "recall@5:0.80,recall@10:0.85,mrr:0.60"
```

### `ObservabilitySettings`

```python
class ObservabilitySettings(BaseSettings):
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    otel_service_name: str = "rag-eval-toolkit"
```

### `OutputSettings`

```python
class OutputSettings(BaseSettings):
    default_output_dir: str = "./reports"
    default_report_formats: str = "json,html,md"
```

## Functions

### `get_settings() -> Settings`

Get the global settings instance (cached).

```python
from rag_eval.config import get_settings
settings = get_settings()
```
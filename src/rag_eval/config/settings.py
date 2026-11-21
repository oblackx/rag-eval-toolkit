"""Settings management using Pydantic Settings."""

from pathlib import Path
from typing import Literal, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """PostgreSQL + pgvector connection settings."""

    model_config = SettingsConfigDict(env_prefix="")

    url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/rag_eval",
        description="PostgreSQL connection URL",
    )

    pool_size: int = Field(default=10, description="Connection pool size")
    pool_timeout: float = Field(default=30.0, description="Pool acquire timeout (seconds)")


class EmbeddingSettings(BaseSettings):
    """Embedding provider configuration."""

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_")

    provider: Literal["ollama", "openai", "sentence_transformers"] = Field(
        default="sentence_transformers",
        description="Embedding provider",
    )
    model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model name",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Ollama base URL (if provider=ollama)",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="API key (if provider=openai)",
    )
    batch_size: int = Field(default=32, description="Batch size for embedding")
    dimensions: Optional[int] = Field(
        default=None,
        description="Embedding dimensions (for providers that support truncation)",
    )


class RerankerSettings(BaseSettings):
    """Cross-encoder reranker configuration."""

    model_config = SettingsConfigDict(env_prefix="RERANKER_")

    provider: Literal["sentence_transformers", "ollama"] = Field(
        default="sentence_transformers",
        description="Reranker provider",
    )
    model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Reranker model name",
    )
    base_url: Optional[str] = Field(default=None, description="Ollama base URL")
    top_k: int = Field(default=50, description="Number of docs to rerank")


class LLMSettings(BaseSettings):
    """LLM provider for generation metrics (faithfulness, relevance)."""

    model_config = SettingsConfigDict(env_prefix="LLM_")

    provider: Literal["ollama", "openai", "anthropic"] = Field(
        default="ollama",
        description="LLM provider",
    )
    model: str = Field(
        default="llama3.1:8b",
        description="LLM model name",
    )
    base_url: Optional[str] = Field(default=None, description="Ollama base URL")
    api_key: Optional[str] = Field(default=None, description="API key")
    temperature: float = Field(default=0.0, description="Sampling temperature")
    max_tokens: int = Field(default=1024, description="Max output tokens")


class RetrievalSettings(BaseSettings):
    """Retrieval behavior defaults."""

    model_config = SettingsConfigDict(env_prefix="")

    default_top_k: int = Field(default=10, description="Default top-K for retrieval")
    hybrid_rrf_k: int = Field(default=60, description="RRF constant k for hybrid search")
    reranker_top_k: int = Field(default=50, description="Docs to rerank before final selection")


class EvaluationSettings(BaseSettings):
    """Evaluation defaults."""

    model_config = SettingsConfigDict(env_prefix="")

    default_metrics: str = Field(
        default="recall@5,recall@10,mrr,ndcg@10,faithfulness,answer_relevance",
        description="Comma-separated default metrics",
    )
    ci_thresholds: str = Field(
        default="recall@5:0.80,recall@10:0.85,mrr:0.60",
        description="CI regression thresholds (metric:value)",
    )


class ObservabilitySettings(BaseSettings):
    """Logging and tracing configuration."""

    model_config = SettingsConfigDict(env_prefix="")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Log level",
    )
    log_format: Literal["json", "text"] = Field(
        default="json",
        description="Log format",
    )
    otel_endpoint: Optional[str] = Field(
        default=None,
        description="OTLP endpoint for traces",
    )
    service_name: str = Field(
        default="rag-eval-toolkit",
        description="Service name for telemetry",
    )


class OutputSettings(BaseSettings):
    """Output and reporting defaults."""

    model_config = SettingsConfigDict(env_prefix="")

    default_output_dir: Path = Field(
        default=Path("./reports"),
        description="Default output directory",
    )
    default_report_formats: str = Field(
        default="json,html,md",
        description="Comma-separated default report formats",
    )


class Settings(BaseSettings):
    """Main settings aggregator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    @field_validator("evaluation")
    @classmethod
    def parse_metrics(cls, v: EvaluationSettings) -> EvaluationSettings:
        return v

    @field_validator("evaluation", mode="before")
    @classmethod
    def parse_thresholds(cls, v: dict) -> dict:
        if isinstance(v, dict) and "ci_thresholds" in v:
            thresholds = v["ci_thresholds"]
            if isinstance(thresholds, str):
                parsed = {}
                for pair in thresholds.split(","):
                    if ":" in pair:
                        metric, value = pair.split(":", 1)
                        parsed[metric.strip()] = float(value.strip())
                v["ci_thresholds_parsed"] = parsed
        return v


# Global settings instance
settings = Settings()
"""Evaluation orchestration runner."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from rag_eval.config import settings
from rag_eval.core.dataset import Dataset, DatasetSample
from rag_eval.core.retriever import BaseRetriever, RetrievalResult, get_retriever
from rag_eval.core.metrics import (
    RetrievalMetrics,
    SystemMetrics,
    compute_retrieval_metrics,
    compute_system_metrics,
    compute_all_metrics,
)
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for a single evaluation run."""

    dataset: Dataset
    retriever_name: str
    retriever_config: dict[str, Any] = field(default_factory=dict)
    top_k: int = 10
    metrics: list[str] = field(default_factory=list)
    batch_size: int = 1
    include_generation: bool = False


@dataclass
class EvaluationResult:
    """Complete evaluation result."""

    run_id: str = field(default_factory=lambda: str(uuid4())[:8])
    config: EvaluationConfig = None
    retriever_name: str = ""
    results: list[RetrievalResult] = field(default_factory=list)
    retrieval_metrics: RetrievalMetrics = None
    system_metrics: SystemMetrics = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "retriever": self.retriever_name,
            "config": {
                "dataset": self.config.dataset.name if self.config else "unknown",
                "top_k": self.config.top_k if self.config else 0,
                "batch_size": self.config.batch_size if self.config else 1,
            },
            "retrieval_metrics": self.retrieval_metrics.to_dict() if self.retrieval_metrics else {},
            "system_metrics": self.system_metrics.to_dict() if self.system_metrics else {},
            "metadata": self.metadata,
            "num_queries": len(self.results),
        }


class EvaluationRunner:
    """Orchestrates evaluation runs."""

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.retriever: BaseRetriever | None = None

    async def __aenter__(self):
        self.retriever = get_retriever(self.config.retriever_name, self.config.retriever_config)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.retriever:
            await self.retriever.close()

    async def run(self, progress: Progress | None = None) -> EvaluationResult:
        """Run the evaluation."""
        logger.info(
            "Starting evaluation",
            retriever=self.config.retriever_name,
            dataset=self.config.dataset.name,
            num_samples=len(self.config.dataset),
        )

        task_id = None
        if progress:
            task_id = progress.add_task(
                f"[cyan]Evaluating {self.config.retriever_name}...",
                total=len(self.config.dataset),
            )

        # Run retrieval for each sample
        results = []
        semaphore = asyncio.Semaphore(self.config.batch_size)

        async def retrieve_with_semaphore(sample: DatasetSample) -> RetrievalResult:
            async with semaphore:
                return await self.retriever.retrieve(
                    query=sample.question,
                    top_k=self.config.top_k,
                )

        # Process in batches
        for i in range(0, len(self.config.dataset), self.config.batch_size):
            batch = self.config.dataset.samples[i : i + self.config.batch_size]
            batch_tasks = [retrieve_with_semaphore(s) for s in batch]
            batch_results = await asyncio.gather(*batch_tasks)

            # Add sample_id to metadata for metric computation
            for j, result in enumerate(batch_results):
                sample = batch[j]
                result.metadata["sample_id"] = sample.id

            results.extend(batch_results)

            if progress:
                progress.update(task_id, advance=len(batch))

        # Compute metrics
        retrieval_metrics = compute_retrieval_metrics(results, self.config.dataset.samples)
        system_metrics = compute_system_metrics(results)

        logger.info(
            "Evaluation completed",
            retriever=self.config.retriever_name,
            metrics=retrieval_metrics.to_dict(),
        )

        return EvaluationResult(
            config=self.config,
            retriever_name=self.config.retriever_name,
            results=results,
            retrieval_metrics=retrieval_metrics,
            system_metrics=system_metrics,
        )

    async def run_batch(self, queries: list[str]) -> list[RetrievalResult]:
        """Run retrieval for a batch of queries (used for compare)."""
        return await self.retriever.retrieve_batch(queries, top_k=self.config.top_k)


async def run_evaluation(
    dataset: Dataset,
    retriever_name: str,
    retriever_config: dict[str, Any] = None,
    top_k: int = 10,
    batch_size: int = 1,
    progress: Progress | None = None,
) -> EvaluationResult:
    """Convenience function to run a single evaluation."""
    config = EvaluationConfig(
        dataset=dataset,
        retriever_name=retriever_name,
        retriever_config=retriever_config or {},
        top_k=top_k,
        batch_size=batch_size,
    )

    async with EvaluationRunner(config) as runner:
        return await runner.run(progress)


async def run_comparison(
    dataset: Dataset,
    retriever_names: list[str],
    retriever_configs: dict[str, dict[str, Any]] = None,
    top_k: int = 10,
    batch_size: int = 1,
) -> dict[str, EvaluationResult]:
    """Run evaluation for multiple retrievers and return comparison."""
    retriever_configs = retriever_configs or {}
    results = {}

    for name in retriever_names:
        config = retriever_configs.get(name, {})
        logger.info("Running comparison evaluation", retriever=name)
        result = await run_evaluation(
            dataset=dataset,
            retriever_name=name,
            retriever_config=config,
            top_k=top_k,
            batch_size=batch_size,
        )
        results[name] = result

    return results
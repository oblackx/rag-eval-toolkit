"""JSON reporter for evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_eval.core.runner import EvaluationResult
from rag_eval.reporters.base import BaseReporter
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class JSONReporter(BaseReporter):
    """Generate JSON report with full evaluation data."""

    name = "json"
    extension = "json"

    def generate(self, result: EvaluationResult, output_dir: Path) -> Path:
        output_path = self.get_output_path(output_dir, result.run_id)

        report = {
            "run_id": result.run_id,
            "retriever": result.retriever_name,
            "config": result.config.__dict__ if result.config else {},
            "retrieval_metrics": result.retrieval_metrics.to_dict() if result.retrieval_metrics else {},
            "system_metrics": result.system_metrics.to_dict() if result.system_metrics else {},
            "metadata": result.metadata,
            "num_queries": len(result.results),
            "query_results": [r.to_dict() for r in result.results],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info("JSON report generated", path=str(output_path))
        return output_path
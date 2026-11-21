"""CI reporter for GitHub Actions annotations and gating."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rag_eval.config import settings
from rag_eval.core.runner import EvaluationResult
from rag_eval.reporters.base import BaseReporter
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class CIReporter(BaseReporter):
    """Generate CI annotations and exit codes for GitHub Actions."""

    name = "ci"
    extension = "txt"

    def __init__(self):
        self.thresholds = self._parse_thresholds()

    def _parse_thresholds(self) -> dict[str, float]:
        """Parse CI thresholds from settings."""
        thresholds = {}
        for pair in settings.evaluation.ci_thresholds.split(","):
            if ":" in pair:
                metric, value = pair.split(":", 1)
                thresholds[metric.strip()] = float(value.strip())
        return thresholds

    def generate(self, result: EvaluationResult, output_dir: Path) -> Path:
        output_path = self.get_output_path(output_dir, result.run_id)

        retrieval = result.retrieval_metrics.to_dict() if result.retrieval_metrics else {}

        # Check thresholds
        passed = True
        annotations = []

        for metric, threshold in self.thresholds.items():
            actual = retrieval.get(metric)
            if actual is not None:
                status = "✅ PASS" if actual >= threshold else "❌ FAIL"
                if actual < threshold:
                    passed = False
                annotations.append(
                    f"{status} {metric}: {actual:.4f} (threshold: {threshold:.4f})"
                )
            else:
                annotations.append(f"⚠️ SKIP {metric}: not computed")

        # Generate GitHub Actions annotations
        gh_annotations = []
        for metric, threshold in self.thresholds.items():
            actual = retrieval.get(metric)
            if actual is not None and actual < threshold:
                gh_annotations.append(
                    f"::error title=RAG Eval Regression::{metric}={actual:.4f} < threshold {threshold:.4f}"
                )

        # Write summary file
        lines = [
            f"RAG Evaluation CI Report: {result.run_id}",
            f"Retriever: {result.retriever_name}",
            f"Overall: {'PASSED' if passed else 'FAILED'}",
            "",
            "Threshold Checks:",
        ] + annotations + [
            "",
            "GitHub Annotations:",
        ] + gh_annotations

        content = "\n".join(lines)
        output_path.write_text(content, encoding="utf-8")

        # Write GitHub Actions annotations to stdout for capture
        for ann in gh_annotations:
            print(ann)

        # Print summary
        print("\n".join(annotations))
        print(f"\nOverall: {'PASSED' if passed else 'FAILED'}")

        # Exit code for CI gating
        if not passed and os.getenv("CI") == "true":
            logger.warning("CI gate failed - regression detected")
            os._exit(1)

        logger.info("CI report generated", path=str(output_path), passed=passed)
        return output_path
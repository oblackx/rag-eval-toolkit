"""Base reporter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from rag_eval.core.runner import EvaluationResult


class BaseReporter(ABC):
    """Abstract base class for report generators."""

    name: str = "base"
    extension: str = "txt"

    @abstractmethod
    def generate(self, result: EvaluationResult, output_dir: Path) -> Path:
        """Generate report from evaluation result.

        Args:
            result: EvaluationResult to report on
            output_dir: Directory to write report files

        Returns:
            Path to generated report file
        """
        pass

    def get_output_path(self, output_dir: Path, run_id: str) -> Path:
        """Get output file path."""
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / f"eval_{run_id}.{self.extension}"

    def _format_metrics(self, metrics: dict[str, Any]) -> str:
        """Format metrics dictionary as string."""
        lines = []
        for key, value in metrics.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.4f}")
            elif isinstance(value, dict):
                lines.append(f"  {key}:")
                for k, v in value.items():
                    lines.append(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
            else:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)
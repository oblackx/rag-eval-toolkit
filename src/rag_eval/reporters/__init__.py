"""Reporters package for evaluation results."""

from rag_eval.reporters.base import BaseReporter
from rag_eval.reporters.ci import CIReporter
from rag_eval.reporters.html import HTMLReporter
from rag_eval.reporters.json import JSONReporter
from rag_eval.reporters.markdown import MarkdownReporter

__all__ = [
    "BaseReporter",
    "CIReporter",
    "HTMLReporter",
    "JSONReporter",
    "MarkdownReporter",
]


def get_reporter(name: str):
    """Factory function to get reporter by name."""
    reporters = {
        "json": JSONReporter,
        "html": HTMLReporter,
        "markdown": MarkdownReporter,
        "md": MarkdownReporter,
        "ci": CIReporter,
    }
    if name not in reporters:
        raise ValueError(f"Unknown reporter: {name}. Available: {list(reporters.keys())}")
    return reporters[name]()

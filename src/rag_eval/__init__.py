"""RAG Eval Toolkit - Production-grade RAG pipeline evaluation & benchmarking."""

__version__ = "0.1.0"
__author__ = "Mohammed Amine ELBOUHALI"
__email__ = "amineelbouhali6@gmail.com"
__license__ = "MIT"

from rag_eval.config import settings, Settings
from rag_eval.core import EvaluationRunner, Dataset, RetrievedDoc
from rag_eval.retrievers import get_retriever, BaseRetriever
from rag_eval.reporters import get_reporter, BaseReporter

__all__ = [
    "settings",
    "Settings",
    "EvaluationRunner",
    "Dataset",
    "RetrievedDoc",
    "get_retriever",
    "BaseRetriever",
    "get_reporter",
    "BaseReporter",
]
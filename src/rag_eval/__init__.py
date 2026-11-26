"""RAG Eval Toolkit - Production-grade RAG pipeline evaluation & benchmarking."""

__version__ = "0.1.0"
__author__ = "Mohammed Amine ELBOUHALI"
__email__ = "amineelbouhali6@gmail.com"
__license__ = "MIT"

from rag_eval.config import Settings, settings
from rag_eval.core import Dataset, EvaluationRunner, RetrievedDoc
from rag_eval.reporters import BaseReporter, get_reporter
from rag_eval.retrievers import BaseRetriever, get_retriever

__all__ = [
    "BaseReporter",
    "BaseRetriever",
    "Dataset",
    "EvaluationRunner",
    "RetrievedDoc",
    "Settings",
    "get_reporter",
    "get_retriever",
    "settings",
]

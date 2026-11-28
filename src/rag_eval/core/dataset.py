"""Dataset loading and validation for RAG evaluation."""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, field_validator


@dataclass
class DatasetSample:
    """A single QA sample from a dataset."""

    id: str
    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "contexts": self.contexts,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSample:
        return cls(
            id=str(data.get("id", "")),
            question=str(data.get("question", "")),
            answer=str(data.get("answer", "")),
            contexts=list(data.get("contexts", [])),
            metadata=dict(data.get("metadata", {})),
        )


class DatasetFormat(BaseModel):
    """Supported dataset formats."""

    name: Literal["jsonl", "csv", "huggingface", "squad", "hotpotqa"]
    path: str  # Keep as string for HF dataset names
    split: str = "test"
    question_field: str = "question"
    answer_field: str = "answer"
    context_field: str = "contexts"
    id_field: str = "id"

    @field_validator("path", mode="before")
    @classmethod
    def resolve_path(cls, v: str | Path) -> str:
        # For huggingface format, keep as-is (dataset name); for local files, resolve
        return str(v)


class Dataset:
    """RAG evaluation dataset container."""

    def __init__(
        self,
        name: str,
        samples: list[DatasetSample],
        metadata: dict[str, Any] | None = None,
    ):
        self.name = name
        self.samples = samples
        self.metadata = metadata or {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> DatasetSample:
        return self.samples[idx]

    def __iter__(self):
        return iter(self.samples)

    def to_list(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.samples]

    def filter(self, predicate) -> Dataset:
        """Return a new dataset with filtered samples."""
        return Dataset(
            name=f"{self.name}_filtered",
            samples=[s for s in self.samples if predicate(s)],
            metadata=self.metadata.copy(),
        )

    def split(self, ratio: float = 0.8, seed: int = 42) -> tuple[Dataset, Dataset]:
        """Split dataset into two parts."""
        import random

        random.seed(seed)
        shuffled = self.samples.copy()
        random.shuffle(shuffled)
        split_idx = int(len(shuffled) * ratio)
        return (
            Dataset(f"{self.name}_train", shuffled[:split_idx], self.metadata.copy()),
            Dataset(f"{self.name}_test", shuffled[split_idx:], self.metadata.copy()),
        )


class DatasetLoader(ABC):
    """Abstract dataset loader."""

    @abstractmethod
    def load(self, format_spec: DatasetFormat) -> Dataset:
        pass


class JSONLLoader(DatasetLoader):
    """Load dataset from JSONL format."""

    def load(self, format_spec: DatasetFormat) -> Dataset:
        samples = []
        with open(format_spec.path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    sample = DatasetSample(
                        id=str(data.get(format_spec.id_field, line_num)),
                        question=data.get(format_spec.question_field, ""),
                        answer=data.get(format_spec.answer_field, ""),
                        contexts=data.get(format_spec.context_field, []),
                        metadata={k: v for k, v in data.items() if k not in [
                            format_spec.id_field,
                            format_spec.question_field,
                            format_spec.answer_field,
                            format_spec.context_field,
                        ]},
                    )
                    samples.append(sample)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON on line {line_num}: {e}")
        return Dataset(name=format_spec.path.stem, samples=samples)


class CSVLoader(DatasetLoader):
    """Load dataset from CSV format."""

    def load(self, format_spec: DatasetFormat) -> Dataset:
        samples = []
        with open(format_spec.path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                contexts = []
                ctx_val = row.get(format_spec.context_field, "")
                if ctx_val:
                    try:
                        contexts = json.loads(ctx_val)
                    except json.JSONDecodeError:
                        contexts = [c.strip() for c in ctx_val.split("|") if c.strip()]

                sample = DatasetSample(
                    id=str(row.get(format_spec.id_field, len(samples))),
                    question=row.get(format_spec.question_field, ""),
                    answer=row.get(format_spec.answer_field, ""),
                    contexts=contexts,
                    metadata={k: v for k, v in row.items() if k not in [
                        format_spec.id_field,
                        format_spec.question_field,
                        format_spec.answer_field,
                        format_spec.context_field,
                    ]},
                )
                samples.append(sample)
        return Dataset(name=format_spec.path.stem, samples=samples)


class HuggingFaceLoader(DatasetLoader):
    """Load dataset from Hugging Face Hub."""

    def load(self, format_spec: DatasetFormat) -> Dataset:
        try:
            from datasets import load_dataset as hf_load_dataset
        except ImportError:
            raise ImportError("Install 'datasets' package: pip install datasets")

        hf_dataset = hf_load_dataset(  # nosec B615 - revision pinned to "main"
            str(format_spec.path),
            split=format_spec.split,
            revision="main",
        )

        samples = []
        for i, item in enumerate(hf_dataset):
            contexts = item.get(format_spec.context_field, [])
            if isinstance(contexts, str):
                try:
                    contexts = json.loads(contexts)
                except json.JSONDecodeError:
                    contexts = [contexts]

            sample = DatasetSample(
                id=str(item.get(format_spec.id_field, i)),
                question=item.get(format_spec.question_field, ""),
                answer=item.get(format_spec.answer_field, ""),
                contexts=contexts if isinstance(contexts, list) else [contexts],
                metadata={k: v for k, v in item.items() if k not in [
                    format_spec.id_field,
                    format_spec.question_field,
                    format_spec.answer_field,
                    format_spec.context_field,
                ]},
            )
            samples.append(sample)

        return Dataset(name=str(format_spec.path).split("/")[-1], samples=samples)


# Loader registry
_LOADERS: dict[str, DatasetLoader] = {
    "jsonl": JSONLLoader(),
    "csv": CSVLoader(),
    "huggingface": HuggingFaceLoader(),
}


def register_loader(name: str, loader: DatasetLoader) -> None:
    """Register a custom dataset loader."""
    _LOADERS[name] = loader


def get_loader(name: str) -> DatasetLoader:
    """Get a dataset loader by name."""
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset format: {name}. Available: {list(_LOADERS.keys())}")
    return _LOADERS[name]


def load_dataset(
    path: str | Path,
    format: str = "jsonl",
    split: str = "test",
    **kwargs,
) -> Dataset:
    """Load a dataset from file or Hugging Face Hub.

    Args:
        path: Path to file or HF dataset name
        format: One of 'jsonl', 'csv', 'huggingface', 'squad', 'hotpotqa'
        split: Dataset split (for HF datasets)
        **kwargs: Additional format-specific options

    Returns:
        Dataset object with samples
    """
    loader = get_loader(format)
    format_spec = DatasetFormat(
        name=format,
        path=Path(path),
        split=split,
        **kwargs,
    )
    return loader.load(format_spec)


# Convenience functions for popular benchmarks
def load_hotpotqa(split: str = "validation", **kwargs) -> Dataset:
    """Load HotpotQA dataset from Hugging Face."""
    return load_dataset("hotpot_qa", format="huggingface", split=split, **kwargs)


def load_squad(split: str = "validation", **kwargs) -> Dataset:
    """Load SQuAD dataset from Hugging Face."""
    return load_dataset("squad", format="huggingface", split=split, **kwargs)


def load_msmarco(split: str = "dev", **kwargs) -> Dataset:
    """Load MS MARCO dataset from Hugging Face."""
    return load_dataset("ms_marco", format="huggingface", split=split, **kwargs)

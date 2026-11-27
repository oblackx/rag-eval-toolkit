# rag_eval.core.dataset

Dataset loading, validation, and management.

## Classes

### `DatasetSample`

Single QA sample with question, answer, and ground-truth contexts.

```python
from rag_eval.core.dataset import DatasetSample

sample = DatasetSample(
    id="sample_1",
    question="What is RAG?",
    answer="Retrieval-Augmented Generation...",
    contexts=[
        "RAG combines retrieval with generation...",
        "The retriever finds relevant documents...",
    ],
    metadata={"source": "hotpotqa", "difficulty": "hard"},
)

# Serialization
data = sample.to_dict()
sample2 = DatasetSample.from_dict(data)
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Unique identifier |
| `question` | `str` | Question text |
| `answer` | `str` | Ground-truth answer |
| `contexts` | `list[str]` | Relevant passages (ground truth) |
| `metadata` | `dict[str, Any]` | Additional metadata |

---

### `DatasetFormat`

Specification for loading a dataset.

```python
from rag_eval.core.dataset import DatasetFormat
from pathlib import Path

format_spec = DatasetFormat(
    name="jsonl",
    path=Path("./data/dataset.jsonl"),
    split="test",
    question_field="question",
    answer_field="answer",
    context_field="contexts",
    id_field="id",
)
```

#### Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | `Literal["jsonl", "csv", "huggingface", "squad", "hotpotqa"]` | — | Format type |
| `path` | `Path` | — | File path or HF dataset name |
| `split` | `str` | `"test"` | Dataset split (HF only) |
| `question_field` | `str` | `"question"` | Question column/field |
| `answer_field` | `str` | `"answer"` | Answer column/field |
| `context_field` | `str` | `"contexts"` | Contexts column/field |
| `id_field` | `str` | `"id"` | ID column/field |

---

### `Dataset`

Container for evaluation samples.

```python
from rag_eval.core.dataset import Dataset, DatasetSample

dataset = Dataset(
    name="hotpotqa_val",
    samples=[sample1, sample2, ...],
    metadata={"source": "huggingface", "split": "validation"},
)

# Access
print(len(dataset))           # Number of samples
print(dataset[0])             # First sample
for sample in dataset:        # Iterate
    print(sample.question)

# Transform
filtered = dataset.filter(lambda s: "hard" in s.metadata.get("difficulty", ""))
train, test = dataset.split(ratio=0.8, seed=42)

# Export
data = dataset.to_list()      # List[dict]
```

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `__len__()` | `int` | Number of samples |
| `__getitem__(idx)` | `DatasetSample` | Get sample by index |
| `__iter__()` | `Iterator[DatasetSample]` | Iterate samples |
| `to_list()` | `list[dict]` | Export as list of dicts |
| `filter(predicate)` | `Dataset` | Filter samples |
| `split(ratio, seed)` | `tuple[Dataset, Dataset]` | Train/test split |

---

### `DatasetLoader` (Abstract)

Base class for custom loaders.

```python
from rag_eval.core.dataset import DatasetLoader, DatasetFormat, Dataset

class MyLoader(DatasetLoader):
    def load(self, format_spec: DatasetFormat) -> Dataset:
        # Your loading logic
        return Dataset(name="custom", samples=...)
```

---

### Built-in Loaders

#### `JSONLLoader`

Loads from JSONL (one JSON object per line).

```python
from rag_eval.core.dataset import load_dataset

dataset = load_dataset("./data/qa.jsonl", format="jsonl")
```

**Expected format:**
```jsonl
{"id": "1", "question": "What is RAG?", "answer": "...", "contexts": ["...", "..."]}
{"id": "2", "question": "How does BM25 work?", "answer": "...", "contexts": ["..."]}
```

#### `CSVLoader`

Loads from CSV with optional JSON contexts column.

```python
dataset = load_dataset("./data/qa.csv", format="csv")
```

**Expected columns:** `id`, `question`, `answer`, `contexts` (JSON array or `|`-separated)

#### `HuggingFaceLoader`

Loads from Hugging Face Hub.

```python
dataset = load_dataset("hotpot_qa", format="huggingface", split="validation")
dataset = load_dataset("squad", format="huggingface", split="validation")
dataset = load_dataset("ms_marco", format="huggingface", split="dev")
```

**Supported datasets:** Any HF dataset with question/answer/contexts fields.

---

### Convenience Functions

```python
from rag_eval.core.dataset import (
    load_dataset,
    load_hotpotqa,
    load_squad,
    load_msmarco,
    register_loader,
    get_loader,
)

# Generic loader
dataset = load_dataset("path/to/file.jsonl", format="jsonl")
dataset = load_dataset("hotpot_qa", format="huggingface", split="validation")

# Benchmark shortcuts
dataset = load_hotpotqa(split="validation")
dataset = load_squad(split="validation")
dataset = load_msmarco(split="dev")

# Custom loader registration
register_loader("my_format", MyLoader())
loader = get_loader("my_format")
```

---

### Loader Registry

```python
from rag_eval.core.dataset import _LOADERS

print(_LOADERS.keys())
# dict_keys(['jsonl', 'csv', 'huggingface'])
```
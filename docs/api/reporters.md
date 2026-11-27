# rag_eval.reporters

Report generators for evaluation results.

## Classes

### `BaseReporter` (ABC)

Abstract base for all reporters.

```python
from rag_eval.reporters.base import BaseReporter
from rag_eval.core.runner import EvaluationResult
from pathlib import Path

class MyReporter(BaseReporter):
    name = "my_format"
    extension = "txt"
    
    def generate(self, result: EvaluationResult, output_dir: Path) -> Path:
        output_path = self.get_output_path(output_dir, result.run_id)
        # Generate report
        output_path.write_text("Custom report")
        return output_path
```

#### Required

| Attribute | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Reporter identifier |
| `extension` | `str` | File extension |

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `generate(result, output_dir)` | `Path` | Generate and save report |
| `get_output_path(output_dir, run_id)` | `Path` | Default: `output_dir/eval_{run_id}.{ext}` |

---

### `JSONReporter`

```python
from rag_eval.reporters.json import JSONReporter

reporter = JSONReporter()
path = reporter.generate(result, Path("./reports"))
```

**Output:** `eval_{run_id}.json` with full evaluation data.

---

### `HTMLReporter`

```python
from rag_eval.reporters.html import HTMLReporter

reporter = HTMLReporter()
path = reporter.generate(result, Path("./reports"))
```

**Output:** `eval_{run_id}.html` with:
- Summary metric cards
- Chart.js bar charts (Recall@K, Precision@K, NDCG@K)
- Query results table
- Dark theme, responsive

---

### `MarkdownReporter`

```python
from rag_eval.reporters.markdown import MarkdownReporter

reporter = MarkdownReporter()
path = reporter.generate(result, Path("./reports"))
```

**Output:** `eval_{run_id}.md` with:
- Formatted metric tables
- Query results table (first 20)
- GitHub-flavored markdown

---

### `CIReporter`

```python
from rag_eval.reporters.ci import CIReporter

reporter = CIReporter()
path = reporter.generate(result, Path("./reports"))
```

**Output:** Console output + `eval_{run_id}.txt` with:
- Threshold pass/fail
- GitHub Actions annotations (`::error`)
- Exit code 1 on regression (if `CI=true`)

#### Thresholds

Configured via `CI_THRESHOLDS` env or settings:

```bash
CI_THRESHOLDS=recall@5:0.80,recall@10:0.85,mrr:0.60,latency_p95:500
```

---

## Registry

```python
from rag_eval.reporters import get_reporter, register_reporter, list_reporters

# Get built-in
reporter = get_reporter("json")
reporter = get_reporter("html")
reporter = get_reporter("markdown")
reporter = get_reporter("ci")

# Register custom
register_reporter("my_format", MyReporter)

# List all
print(list_reporters())
# ['json', 'html', 'markdown', 'ci', 'my_format']
```

---

## Usage

### CLI

```bash
# Single format
rag-eval run --dataset hotpotqa --retriever hybrid --format json

# Multiple formats
rag-eval run --dataset hotpotqa --retriever hybrid --format json,html,md

# CI mode
rag-eval ci --dataset hotpotqa --retriever hybrid --baseline main
```

### Programmatic

```python
from rag_eval.reporters import get_reporter
from pathlib import Path

for fmt in ["json", "html", "md", "ci"]:
    reporter = get_reporter(fmt)
    path = reporter.generate(result, Path("./reports"))
    print(f"{fmt}: {path}")
```

---

## Report Output

### JSON Structure

```json
{
  "run_id": "a1b2c3d4",
  "retriever": "hybrid",
  "config": {"dataset": "hotpotqa", "top_k": 10},
  "retrieval_metrics": {"recall@5": 0.72, "mrr": 0.58},
  "system_metrics": {"latency_ms": 145.2, "throughput_qps": 6.89},
  "query_results": [...]
}
```

### HTML Features

- Interactive Chart.js charts
- Sortable query table
- Responsive dark theme
- No external dependencies (CDN Chart.js)

### Markdown Features

- GitHub-rendered tables
- Truncated query preview
- First 20 results only

### CI Features

- Threshold validation
- `::error` annotations for GitHub Actions
- Non-zero exit on regression
- Human-readable summary
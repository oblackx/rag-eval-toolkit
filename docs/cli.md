# CLI Reference

Complete command reference for `rag-eval`.

## Global Options

```bash
rag-eval [OPTIONS] COMMAND [ARGS]...

Options:
  --help          Show this message and exit.
  --version       Show version and exit.
```

## Commands

### `rag-eval init`

Initialize configuration file (`.env`) in current directory.

```bash
rag-eval init
```

Creates `.env` with default settings. Edit to customize.

---

### `rag-eval config`

Manage configuration.

```bash
rag-eval config [OPTIONS] COMMAND [ARGS]...
```

#### `config show`

Display current configuration (merges all sources).

```bash
rag-eval config show
```

#### `config init`

Create `.env` file with defaults.

```bash
rag-eval config init
```

#### `config set-db`

Set database URL in `.env`.

```bash
rag-eval config set-db postgresql://user:pass@host:5432/dbname
```

#### `config set`

Set any configuration key.

```bash
rag-eval config set EMBEDDING_PROVIDER ollama
rag-eval config set EMBEDDING_MODEL nomic-embed-text
rag-eval config set DEFAULT_TOP_K 20
```

#### `config get`

Get a configuration value.

```bash
rag-eval config get EMBEDDING_PROVIDER
```

---

### `rag-eval run`

Run a single evaluation.

```bash
rag-eval run [OPTIONS]
```

**Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--dataset` | `-d` | — | Dataset name (hotpotqa, squad, msmarco, or path to JSONL/CSV) |
| `--retriever` | `-r` | `hybrid` | Retriever: `dense`, `sparse`, `hybrid`, `reranked` |
| `--top-k` | `-k` | `10` | Number of documents to retrieve |
| `--batch-size` | `-b` | `1` | Concurrent queries |
| `--format` | `-f` | `json,html,md` | Output formats (comma-separated) |
| `--output-dir` | `-o` | `./reports` | Output directory |
| `--config` | `-c` | — | Retriever config as JSON |
| `--metrics` | `-m` | default | Metrics to compute |
| `--no-generation` | | | Skip generation metrics |

**Examples:**

```bash
# Basic run
rag-eval run --dataset hotpotqa --retriever hybrid

# Custom top-K and batch size
rag-eval run --dataset squad --retriever dense --top-k 20 --batch-size 4

# Custom retriever config
rag-eval run --dataset hotpotqa --retriever dense \
  --config '{"table": "my_docs", "embedding_column": "vec"}'

# Only JSON output
rag-eval run --dataset msmarco --retriever reranked --format json

# With generation metrics (requires LLM)
rag-eval run --dataset hotpotqa --retriever hybrid --metrics recall@5,faithfulness
```

---

### `rag-eval compare`

Compare multiple retrievers on the same dataset.

```bash
rag-eval compare [OPTIONS]
```

**Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--dataset` | `-d` | — | Dataset name or path |
| `--retrievers` | `-r` | `dense,sparse,hybrid,reranked` | Comma-separated retriever names |
| `--top-k` | `-k` | `10` | Top-K for all retrievers |
| `--batch-size` | `-b` | `1` | Concurrent queries |
| `--format` | `-f` | `json,html,md` | Output formats |
| `--output-dir` | `-o` | `./reports` | Output directory |
| `--configs` | `-c` | — | Per-retriever configs as JSON |

**Examples:**

```bash
# Compare all retrievers
rag-eval compare --dataset hotpotqa

# Custom retriever list
rag-eval compare --dataset squad --retrievers dense,hybrid,reranked

# With per-retriever configs
rag-eval compare --dataset hotpotqa \
  --configs '{"dense": {"table": "docs"}, "hybrid": {"rrf_k": 100}}'
```

---

### `rag-eval baseline`

Manage baseline evaluations for regression testing.

```bash
rag-eval baseline [OPTIONS] COMMAND [ARGS]...
```

#### `baseline save`

Save current evaluation as baseline.

```bash
rag-eval baseline save --name my-baseline
```

#### `baseline list`

List saved baselines.

```bash
rag-eval baseline list
```

#### `baseline show`

Show baseline details.

```bash
rag-eval baseline show --name my-baseline
```

#### `baseline delete`

Delete a baseline.

```bash
rag-eval baseline delete --name old-baseline
```

---

### `rag-eval ci`

Run evaluation in CI mode (exits non-zero on regression).

```bash
rag-eval ci [OPTIONS]
```

**Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--dataset` | `-d` | — | Dataset name |
| `--retriever` | `-r` | `hybrid` | Retriever to evaluate |
| `--baseline` | `-b` | — | Baseline name to compare against |
| `--threshold` | `-t` | from config | Threshold as `metric:value` (repeatable) |
| `--top-k` | `-k` | `10` | Top-K for retrieval |
| `--format` | `-f` | `json` | Output format |

**Examples:**

```bash
# CI with baseline comparison
rag-eval ci --dataset hotpotqa --retriever hybrid --baseline main

# CI with explicit thresholds
rag-eval ci --dataset squad --retriever dense \
  --threshold recall@5:0.80 --threshold mrr:0.60

# GitHub Actions usage
# - name: Run RAG Evaluation
#   run: rag-eval ci --dataset ${{ matrix.dataset }} --retriever ${{ matrix.retriever }} --baseline main
```

**Exit Codes:**
- `0` — All thresholds passed
- `1` — Regression detected (threshold failed)
- `2` — Configuration error
- `3` — Runtime error

---

### `rag-eval dataset`

Manage datasets.

```bash
rag-eval dataset [OPTIONS] COMMAND [ARGS]...
```

#### `dataset list`

List available datasets.

```bash
rag-eval dataset list
```

#### `dataset info`

Show dataset information.

```bash
rag-eval dataset info --name hotpotqa
```

#### `dataset validate`

Validate dataset format.

```bash
rag-eval dataset validate --path ./data/my_dataset.jsonl
```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Regression detected (CI mode) |
| 2 | Configuration error |
| 3 | Runtime error (DB connection, etc.) |
| 4 | Invalid arguments |

## Environment Variables

All CLI options can be set via environment variables with `RAG_EVAL_` prefix:

```bash
export RAG_EVAL_DATABASE_URL=postgresql://...
export RAG_EVAL_DEFAULT_TOP_K=20
export RAG_EVAL_EMBEDDING_PROVIDER=ollama
```

## Configuration File

The CLI reads from `.env` in the current directory or parent directories:

```bash
# .env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag_eval
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DEFAULT_TOP_K=10
DEFAULT_REPORT_FORMATS=json,html,md
```

## Examples

### Complete Workflow

```bash
# 1. Initialize project
rag-eval init

# 2. Configure database
rag-eval config set-db postgresql://user:pass@host:5432/db

# 3. Prepare datasets
python scripts/benchmark.py prepare --datasets hotpotqa,squad

# 4. Run comparison
rag-eval compare --dataset hotpotqa --retrievers dense,sparse,hybrid,reranked

# 5. Save baseline
rag-eval baseline save --name v1.0

# 6. Later: CI check
rag-eval ci --dataset hotpotqa --retriever hybrid --baseline v1.0
```

### Docker Usage

```bash
# Build image
docker build -t rag-eval-toolkit .

# Run evaluation
docker run --rm \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:5432/rag_eval \
  -v $(pwd)/reports:/app/reports \
  rag-eval-toolkit run --dataset hotpotqa --retriever hybrid
```

### GitHub Actions

```yaml
# .github/workflows/rag-eval.yml
name: RAG Evaluation

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  evaluate:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: pgvector/pgvector:pg16
        env:
          POSTGRES_USER: postgres
          POSTGRES_PASSWORD: postgres
          POSTGRES_DB: rag_eval
        ports:
          - 5432:5432
        options: --health-cmd "pg_isready -U postgres" --health-interval 5s --health-timeout 5s --health-retries 5

    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e ".[dev]"
      - run: PGPASSWORD=postgres psql -h localhost -U postgres -d rag_eval -f scripts/init_db.sql
      - run: rag-eval ci --dataset hotpotqa --retriever hybrid --baseline main
```
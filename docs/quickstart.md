# Quickstart

Get RAG Eval Toolkit running in 5 minutes.

## Prerequisites

- Python 3.11+
- PostgreSQL 16+ with pgvector extension
- Docker (recommended for PostgreSQL)

## 1. Start PostgreSQL with pgvector

Using Docker (recommended):

```bash
docker run -d \
  --name rag-eval-postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=rag_eval \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

Or use the provided docker-compose:

```bash
docker-compose up -d postgres
```

## 2. Install the Toolkit

```bash
git clone https://github.com/oblackx/rag-eval-toolkit.git
cd rag-eval-toolkit
pip install -e ".[dev]"
```

## 3. Initialize Configuration

```bash
rag-eval init
```

This creates a `.env` file with default settings. Edit it to configure your database:

```bash
# .env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag_eval
```

Or use the CLI:

```bash
rag-eval config --set-db postgresql://postgres:postgres@localhost:5432/rag_eval
```

## 4. Initialize Database Schema

```bash
# Using the init script
PGPASSWORD=postgres psql -h localhost -U postgres -d rag_eval -f scripts/init_db.sql

# Or let docker-compose handle it (runs automatically)
docker-compose up -d
```

## 5. Load Sample Data

```bash
# Download and prepare benchmark datasets
python scripts/benchmark.py prepare --datasets hotpotqa,squad,msmarco

# Or load into database manually
python -c "
import asyncio
from rag_eval.core.dataset import load_hotpotqa
from rag_eval.retrievers.dense import DenseRetriever

async def main():
    dataset = load_hotpotqa(split='validation')
    print(f'Loaded {len(dataset)} samples')
    # Insert into database using DenseRetriever or direct SQL

asyncio.run(main())
"
```

## 6. Run Your First Evaluation

```bash
# Quick evaluation with HotpotQA
rag-eval run --dataset hotpotqa --retriever hybrid --top-k 10

# Compare multiple retrievers
rag-eval compare --dataset squad --retrievers dense,sparse,hybrid,reranked

# Generate HTML report
rag-eval run --dataset hotpotqa --retriever hybrid --output-dir ./reports --format html
```

## 7. View Results

```bash
# JSON output (default)
cat reports/eval_*.json

# HTML report (open in browser)
open reports/eval_*.html

# Markdown for GitHub
cat reports/eval_*.md
```

## Next Steps

- [Configuration](configuration.md) — Customize embeddings, rerankers, LLMs
- [CLI Reference](cli.md) — All commands and options
- [Retrievers](retrievers.md) — Understand each retrieval strategy
- [Metrics](metrics.md) — Learn what metrics are computed
- [Reporters](reporters.md) — Customize output formats

## Troubleshooting

### Database Connection Failed

```bash
# Check PostgreSQL is running
docker ps | grep postgres

# Check connection
pg_isready -h localhost -U postgres -d rag_eval
```

### pgvector Extension Missing

```bash
# Connect and enable
psql -h localhost -U postgres -d rag_eval -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### Import Errors

```bash
# Reinstall with dev dependencies
pip install -e ".[dev]"
```

### Out of Memory (Large Datasets)

```bash
# Reduce batch size
rag-eval run --dataset hotpotqa --retriever hybrid --batch-size 1
```
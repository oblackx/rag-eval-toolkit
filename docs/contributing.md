# Contributing

Thank you for contributing to RAG Eval Toolkit!

## Development Setup

```bash
# Clone and install
git clone https://github.com/oblackx/rag-eval-toolkit.git
cd rag-eval-toolkit
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Running Tests

```bash
# Unit tests (no database)
pytest tests/unit -v

# Integration tests (requires PostgreSQL)
docker-compose up -d postgres
pytest tests/integration -v

# All tests with coverage
pytest --cov=rag_eval --cov-report=html
```

## Code Quality

```bash
# Lint
ruff check .

# Format
ruff format .

# Type check
mypy src/
```

## Adding a New Retriever

1. Create `src/rag_eval/retrievers/my_retriever.py`:
```python
from rag_eval.core.retriever import BaseRetriever, RetrievalResult
from rag_eval.retrievers.base import BaseRetriever

class MyRetriever(BaseRetriever):
    name = "my_retriever"
    
    async def initialize(self): ...
    async def retrieve(self, query, top_k=10, **kwargs): ...
    async def close(self): ...
```

2. Register in `src/rag_eval/retrievers/__init__.py`:
```python
from .my_retriever import MyRetriever
from rag_eval.core.retriever import register_retriever
register_retriever("my_retriever", MyRetriever)
```

3. Add tests in `tests/integration/test_my_retriever.py`

4. Update documentation in `docs/retrievers.md` and `docs/api/retrievers.md`

## Adding a New Reporter

1. Create `src/rag_eval/reporters/my_reporter.py`:
```python
from rag_eval.reporters.base import BaseReporter
from rag_eval.core.runner import EvaluationResult
from pathlib import Path

class MyReporter(BaseReporter):
    name = "my_format"
    extension = "txt"
    
    def generate(self, result: EvaluationResult, output_dir: Path) -> Path:
        ...
```

2. Register in `src/rag_eval/reporters/__init__.py`:
```python
from .my_reporter import MyReporter
from rag_eval.reporters import register_reporter
register_reporter("my_format", MyReporter)
```

## Adding a New Metric

1. Add function to `src/rag_eval/core/metrics.py`
2. Update `compute_all_metrics` if needed
3. Add tests in `tests/unit/test_metrics.py`
4. Update `docs/metrics.md`

## Pull Request Process

1. Fork the repository
2. Create feature branch: `git checkout -b feature/my-feature`
3. Make changes with tests
4. Run quality checks: `ruff check . && mypy src/ && pytest`
5. Submit PR with clear description

## Code Style

- **Type hints**: Required for all public APIs
- **Docstrings**: Google style for all public classes/functions
- **Async**: Use `async/await` for I/O operations
- **Logging**: Use structured logging (`logger.info("msg", key=value)`)
- **Errors**: Use specific exceptions, not generic `Exception`

## Commit Messages

Follow conventional commits:
```
feat: add new retriever
fix: handle empty query in sparse retriever
docs: update CLI reference
test: add integration test for hybrid retriever
refactor: simplify metrics computation
```

## Reporting Issues

- Use GitHub Issues
- Include: Python version, OS, error traceback
- Minimal reproduction case
- Expected vs actual behavior

## Security

Report security vulnerabilities privately to: amineelbouhali6@gmail.com
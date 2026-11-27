# rag_eval.utils

Utility modules for logging, timing, and resilience.

## Modules

- `rag_eval.utils.logging` — Structured logging
- `rag_eval.utils.timing` — Latency measurement
- `rag_eval.utils.resilience` — Retry/circuit breaker

---

## `rag_eval.utils.logging`

Structured logging with JSON/text output.

### `get_logger(name) -> Logger`

Get a structured logger instance.

```python
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

logger.info("Evaluation started", retriever="hybrid", dataset="hotpotqa")
logger.warning("Slow query", latency_ms=500, threshold=300)
logger.error("Connection failed", error=str(e))
logger.debug("Cache hit", key="embedding:query123")
```

### `setup_logging(level="INFO", format="json")`

Configure global logging.

```python
from rag_eval.utils.logging import setup_logging

# JSON format (default)
setup_logging(level="INFO", format="json")

# Text format for development
setup_logging(level="DEBUG", format="text")
```

### Log Output

**JSON:**
```json
{"level": "INFO", "message": "Evaluation started", "retriever": "hybrid", "dataset": "hotpotqa", "timestamp": "2026-01-15T10:30:00.123Z"}
```

**Text:**
```
2026-01-15 10:30:00 INFO Evaluation started retriever=hybrid dataset=hotpotqa
```

---

## `rag_eval.utils.timing`

High-precision timing utilities.

### `Timer` Context Manager

```python
from rag_eval.utils.timing import Timer

with Timer() as timer:
    result = await retriever.retrieve("query", top_k=10)

print(f"Latency: {timer.elapsed_ms:.1f}ms")
# Latency: 145.2ms
```

### `timer()` Decorator

```python
from rag_eval.utils.timing import timer

@timer
async def retrieve_and_process(query: str):
    return await retriever.retrieve(query, top_k=10)

# Automatically logs timing
result = await retrieve_and_process("machine learning")
# Logs: "retrieve_and_process took 145.2ms"
```

### `measure_latency(coro) -> tuple[result, latency_ms]`

Measure coroutine latency.

```python
from rag_eval.utils.timing import measure_latency

result, latency = await measure_latency(retriever.retrieve("query", top_k=10))
print(f"Result: {result.num_results} docs, Latency: {latency:.1f}ms")
```

---

## `rag_eval.utils.resilience`

Retry policies and circuit breakers.

### `retry` Decorator

```python
from rag_eval.utils.resilience import retry
from tenacity import stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(ConnectionError),
)
async def connect_to_database():
    return await asyncpg.connect(DATABASE_URL)
```

### `CircuitBreaker`

```python
from rag_eval.utils.resilience import CircuitBreaker

breaker = CircuitBreaker(
    failure_threshold=5,
    recovery_timeout=30,
    expected_exception=ConnectionError,
)

@breaker
async def call_external_api():
    return await httpx.post(...)
```

### Pre-configured Policies

```python
from rag_eval.utils.resilience import (
    DATABASE_RETRY_POLICY,
    HTTP_RETRY_POLICY,
    EMBEDDING_RETRY_POLICY,
)

@DATABASE_RETRY_POLICY
async def db_operation():
    ...

@HTTP_RETRY_POLICY
async def http_request():
    ...
```

---

## Usage in Project

```python
# In retrievers/dense.py
from rag_eval.utils.logging import get_logger
from rag_eval.utils.timing import Timer

logger = get_logger(__name__)

async def retrieve(self, query, top_k=10):
    with Timer() as timer:
        # ... retrieval logic
        pass
    
    logger.info("Retrieval completed", 
                query=query[:50], 
                latency_ms=timer.elapsed_ms,
                num_results=len(docs))
```
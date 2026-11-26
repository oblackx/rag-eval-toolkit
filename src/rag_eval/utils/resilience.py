"""Resilience patterns: retry, circuit breaker, timeout."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, TypeVar

from tenacity import (
    after_log,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tenacity import (
    retry as tenacity_retry,
)

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


def retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
):
    """Decorator for retrying async functions with exponential backoff."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            attempt = 0
            delay = base_delay

            while True:
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    attempt += 1
                    if attempt >= max_attempts:
                        logger.error(
                            "Max retry attempts reached",
                            function=func.__name__,
                            attempts=attempt,
                            error=str(e),
                        )
                        raise

                    logger.warning(
                        "Retrying after failure",
                        function=func.__name__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=delay,
                        error=str(e),
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, max_delay)

        return wrapper

    return decorator


def sync_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
):
    """Decorator for retrying sync functions with exponential backoff."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            attempt = 0
            delay = base_delay

            while True:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempt += 1
                    if attempt >= max_attempts:
                        logger.error(
                            "Max retry attempts reached",
                            function=func.__name__,
                            attempts=attempt,
                            error=str(e),
                        )
                        raise

                    logger.warning(
                        "Retrying after failure",
                        function=func.__name__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=delay,
                        error=str(e),
                    )
                    time.sleep(delay)
                    delay = min(delay * 2, max_delay)

        return wrapper

    return decorator


# Tenacity-based retry for more control
def tenacity_retry_decorator(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
):
    """Tenacity-based retry decorator with logging."""
    return tenacity_retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=base_delay, max=max_delay),
        retry=retry_if_exception_type(exceptions),
        before_sleep=before_sleep_log(logger, "WARNING"),
        after=after_log(logger, "INFO"),
    )


@dataclass
class CircuitBreakerState:
    """State of a circuit breaker."""

    failures: int = 0
    successes: int = 0
    last_failure_time: float = 0
    state: str = "closed"  # closed, open, half-open


class CircuitBreaker:
    """Circuit breaker pattern for preventing cascade failures."""

    def __init__(
        self,
        failure_threshold: int = 5,
        success_threshold: int = 2,
        timeout: float = 30.0,
        exceptions: tuple[type[Exception], ...] = (Exception,),
    ):
        self.failure_threshold = failure_threshold
        self.success_threshold = success_threshold
        self.timeout = timeout
        self.exceptions = exceptions
        self._state = CircuitBreakerState()
        self._lock = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        if self._state.state == "open":
            # Check if timeout has passed to transition to half-open
            if time.time() - self._state.last_failure_time > self.timeout:
                return False  # Will transition to half-open on next call
            return True
        return False

    async def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """Execute function with circuit breaker protection."""
        async with self._lock:
            if self.is_open:
                raise CircuitBreakerOpenError("Circuit breaker is open")

        try:
            result = await func(*args, **kwargs)
            await self._on_success()
            return result
        except self.exceptions:
            await self._on_failure()
            raise

    async def _on_success(self):
        async with self._lock:
            self._state.successes += 1
            self._state.failures = 0

            if self._state.state == "half-open":
                if self._state.successes >= self.success_threshold:
                    self._state.state = "closed"
                    logger.info("Circuit breaker closed")

    async def _on_failure(self):
        async with self._lock:
            self._state.failures += 1
            self._state.successes = 0
            self._state.last_failure_time = time.time()

            if self._state.state == "half-open":
                self._state.state = "open"
                logger.warning("Circuit breaker opened after half-open failure")
            elif self._state.failures >= self.failure_threshold:
                self._state.state = "open"
                logger.warning("Circuit breaker opened", failures=self._state.failures)

    def get_state(self) -> dict[str, Any]:
        return {
            "state": self._state.state,
            "failures": self._state.failures,
            "successes": self._state.successes,
        }


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open."""


# Global circuit breaker registry
_circuit_breakers: dict[str, CircuitBreaker] = {}


def get_circuit_breaker(name: str, **kwargs) -> CircuitBreaker:
    """Get or create a circuit breaker by name."""
    if name not in _circuit_breakers:
        _circuit_breakers[name] = CircuitBreaker(**kwargs)
    return _circuit_breakers[name]


def circuit_breaker(
    name: str,
    failure_threshold: int = 5,
    success_threshold: int = 2,
    timeout: float = 30.0,
):
    """Decorator for adding circuit breaker to async function."""
    cb = get_circuit_breaker(
        name,
        failure_threshold=failure_threshold,
        success_threshold=success_threshold,
        timeout=timeout,
    )

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            return await cb.call(func, *args, **kwargs)

        return wrapper

    return decorator

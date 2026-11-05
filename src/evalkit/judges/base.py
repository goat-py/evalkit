"""Judge protocol, retry wrapper and factory."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from evalkit.exceptions import (
    ConfigError,
    RateLimitError,
    RetriesExhaustedError,
    ServerError,
)
from evalkit.limiters import RateLimiter
from evalkit.logging import get_logger

if TYPE_CHECKING:
    from evalkit.config import JudgeConfig

logger = get_logger(__name__)

MAX_RETRY_DELAY = 60.0


@runtime_checkable
class JudgeLLM(Protocol):
    """Anything that can answer a prompt with text."""

    async def judge(self, prompt: str) -> str:
        """Send ``prompt`` to the model and return its text reply.

        Args:
            prompt: The full prompt text.

        Returns:
            The model's reply.
        """
        ...


class RetryingJudge:
    """Wrap a judge with rate limiting and retries.

    Only :class:`~evalkit.exceptions.RateLimitError` and
    :class:`~evalkit.exceptions.ServerError` are retried. Everything else (invalid key, missing
    model, daily limit) is permanent and propagates immediately. Cancellation is never
    swallowed.

    Args:
        inner: The judge to wrap.
        max_attempts: Total attempts per call (first try plus retries). Must be >= 1.
        backoff_base: Base of the exponential backoff in seconds: the n-th retry waits
            ``backoff_base ** (n - 1)`` seconds, unless the server sent ``Retry-After``.
        limiter: Optional limiter awaited before every attempt.
        sleep: Awaitable sleep function; injectable for tests.

    Raises:
        ValueError: If ``max_attempts`` is less than 1.
    """

    def __init__(
        self,
        inner: JudgeLLM,
        max_attempts: int = 4,
        backoff_base: float = 2.0,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """Create the wrapper."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self._inner = inner
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._limiter = limiter
        self._sleep = sleep

    def _delay_for(self, attempt: int, exc: Exception) -> float:
        """Compute how long to wait after failed attempt number ``attempt``.

        Args:
            attempt: 1-based number of the attempt that just failed.
            exc: The exception it raised.

        Returns:
            Seconds to sleep. ``Retry-After`` wins over exponential backoff.
        """
        if isinstance(exc, RateLimitError) and exc.retry_after is not None:
            return min(max(exc.retry_after, 0.0), MAX_RETRY_DELAY)
        return min(self._backoff_base ** (attempt - 1), MAX_RETRY_DELAY)

    async def judge(self, prompt: str) -> str:
        """Call the wrapped judge, retrying transient failures.

        Args:
            prompt: The full prompt text.

        Returns:
            The model's reply.

        Raises:
            RetriesExhaustedError: If every attempt failed with a retryable error.
            DailyLimitExceeded: If the limiter's daily budget is spent.
            JudgeError: For permanent backend failures.
            ModelNotFoundError: If the backend does not know the model.
            asyncio.CancelledError: Immediately, if the task is cancelled.
        """
        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            if self._limiter is not None:
                await self._limiter.acquire()
            try:
                return await self._inner.judge(prompt)
            except asyncio.CancelledError:
                raise
            except (RateLimitError, ServerError) as exc:
                last_exc = exc
                if attempt == self._max_attempts:
                    break
                delay = self._delay_for(attempt, exc)
                logger.warning(
                    "Judge attempt %d/%d failed (%s). Retrying in %.1fs.",
                    attempt,
                    self._max_attempts,
                    exc,
                    delay,
                )
                await self._sleep(delay)
        assert last_exc is not None  # loop ran at least once and only exits via break
        raise RetriesExhaustedError(
            f"Judge failed after {self._max_attempts} attempts: {last_exc}",
            last_exception=last_exc,
        )


def build_judge(config: JudgeConfig) -> JudgeLLM:
    """Create the judge described by ``config``.

    Args:
        config: Judge settings from the YAML file.

    Returns:
        A judge. OpenRouter and Ollama judges are wrapped in :class:`RetryingJudge` with a
        :class:`~evalkit.limiters.RateLimiter`; the mock judge is returned bare.

    Raises:
        ConfigError: If the provider is unknown or the OpenRouter API key is not set.

    Example:
        >>> from evalkit.config import JudgeConfig
        >>> build_judge(JudgeConfig(provider="mock")).__class__.__name__
        'MockJudge'
    """
    from evalkit.judges.mock import MockJudge
    from evalkit.judges.ollama import OllamaJudge
    from evalkit.judges.openrouter import OpenRouterJudge

    model = config.model or ""
    inner: JudgeLLM
    if config.provider == "mock":
        return MockJudge()
    if config.provider == "openrouter":
        api_key = os.environ.get(config.api_key_env, "").strip()
        if not api_key:
            raise ConfigError(
                f"Environment variable {config.api_key_env} is not set. Create a free key at "
                "https://openrouter.ai/keys and run: "
                f"export {config.api_key_env}=sk-or-..., or use provider: ollama."
            )
        inner = OpenRouterJudge(
            api_key=api_key,
            model=model,
            base_url=config.base_url or OpenRouterJudge.DEFAULT_BASE_URL,
            timeout=config.timeout,
        )
    elif config.provider == "ollama":
        inner = OllamaJudge(model=model, base_url=config.base_url, timeout=config.timeout)
    else:
        raise ConfigError(
            f"Unknown judge provider '{config.provider}'. Use openrouter, ollama or mock."
        )
    limiter = RateLimiter(rpm=config.max_rpm, rpd=config.max_rpd)
    return RetryingJudge(
        inner,
        max_attempts=config.max_attempts,
        backoff_base=config.backoff_base,
        limiter=limiter,
    )

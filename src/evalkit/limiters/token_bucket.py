"""Async rate limiting: a token bucket for RPM and a counter for RPD."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import date

from evalkit.exceptions import DailyLimitExceeded


class TokenBucket:
    """Classic token bucket for smoothing request bursts.

    The bucket holds up to ``capacity`` tokens and refills continuously at ``rate`` tokens per
    second. :meth:`acquire` takes one token, sleeping until one is available.

    Args:
        rate: Tokens added per second. Must be positive.
        capacity: Maximum number of stored tokens. Must be at least 1.

    Raises:
        ValueError: If ``rate`` or ``capacity`` is not positive.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        """Create a full bucket."""
        if rate <= 0 or capacity < 1:
            raise ValueError("TokenBucket needs rate > 0 and capacity >= 1.")
        self._rate = rate
        self._capacity = capacity
        self._tokens = capacity
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        """Add the tokens earned since the last call."""
        now = time.monotonic()
        elapsed = now - self._updated
        self._updated = now
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)

    async def acquire(self) -> None:
        """Take one token, waiting if the bucket is empty.

        The lock is held while sleeping so waiters are served in FIFO order. If the task is
        cancelled during the sleep, the lock is released by the context manager and no token
        is consumed.

        Raises:
            asyncio.CancelledError: If the waiting task is cancelled.
        """
        async with self._lock:
            self._refill()
            while self._tokens < 1:
                await asyncio.sleep((1 - self._tokens) / self._rate)
                self._refill()
            self._tokens -= 1


class RateLimiter:
    """Combined requests-per-minute and requests-per-day limiter.

    Args:
        rpm: Requests per minute. ``0`` disables the per-minute limit.
        rpd: Requests per day. ``0`` disables the daily cap.
        today: Callable returning the current date; injectable for tests.

    Example:
        >>> limiter = RateLimiter(rpm=60, rpd=0)
        >>> asyncio.run(limiter.acquire())
    """

    def __init__(self, rpm: int, rpd: int, today: Callable[[], date] = date.today) -> None:
        """Create the limiter."""
        self._rpd = rpd
        self._today = today
        self._day = today()
        self._count = 0
        # Capacity 1 means no bursts: requests are spaced 60/rpm seconds apart.
        self._bucket = TokenBucket(rate=rpm / 60.0, capacity=1) if rpm > 0 else None

    @property
    def used_today(self) -> int:
        """Number of requests granted for the current day."""
        return self._count

    def _roll_day(self) -> None:
        """Reset the daily counter when the date has changed."""
        current = self._today()
        if current != self._day:
            self._day = current
            self._count = 0

    async def acquire(self) -> None:
        """Wait for permission to send one request.

        The daily counter is only incremented after the per-minute wait finishes, so a task
        cancelled while waiting never consumes daily budget.

        Raises:
            DailyLimitExceeded: If the daily budget is already spent.
            asyncio.CancelledError: If the waiting task is cancelled.
        """
        self._roll_day()
        if self._rpd > 0 and self._count >= self._rpd:
            raise DailyLimitExceeded(
                f"Daily limit of {self._rpd} judge requests reached. "
                "Wait until tomorrow, raise judge.max_rpd, or switch to a local Ollama judge."
            )
        if self._bucket is not None:
            await self._bucket.acquire()
        # Re-check after waiting: the date may have rolled or other tasks may have used budget.
        self._roll_day()
        if self._rpd > 0 and self._count >= self._rpd:
            raise DailyLimitExceeded(
                f"Daily limit of {self._rpd} judge requests reached. "
                "Wait until tomorrow, raise judge.max_rpd, or switch to a local Ollama judge."
            )
        self._count += 1

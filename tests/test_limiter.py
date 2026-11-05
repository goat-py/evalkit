"""Tests for TokenBucket and RateLimiter."""

from __future__ import annotations

import asyncio
import time
from datetime import date, timedelta

import pytest

from evalkit.exceptions import DailyLimitExceeded
from evalkit.limiters import RateLimiter, TokenBucket


async def test_rpm_enforcement_spaces_requests() -> None:
    # 120 RPM = one request every 0.5 s. Five requests: the first is free, four wait 0.5 s each.
    limiter = RateLimiter(rpm=120, rpd=0)
    started = time.monotonic()
    await asyncio.gather(*(limiter.acquire() for _ in range(5)))
    assert time.monotonic() - started >= 1.9
    assert limiter.used_today == 5


async def test_rpd_enforcement() -> None:
    limiter = RateLimiter(rpm=0, rpd=3)
    for _ in range(3):
        await limiter.acquire()
    with pytest.raises(DailyLimitExceeded, match="Daily limit of 3"):
        await limiter.acquire()
    assert limiter.used_today == 3


async def test_daily_counter_resets_when_date_changes() -> None:
    current = {"day": date(2026, 1, 1)}
    limiter = RateLimiter(rpm=0, rpd=1, today=lambda: current["day"])
    await limiter.acquire()
    with pytest.raises(DailyLimitExceeded):
        await limiter.acquire()
    current["day"] += timedelta(days=1)
    await limiter.acquire()
    assert limiter.used_today == 1


async def test_cancellation_does_not_consume_budget() -> None:
    limiter = RateLimiter(rpm=6, rpd=5)  # one request per 10 s
    await limiter.acquire()  # immediate, uses the only token
    waiter = asyncio.create_task(limiter.acquire())
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert limiter.used_today == 1


async def test_cancellation_releases_bucket_lock() -> None:
    bucket = TokenBucket(rate=2.0, capacity=1)
    await bucket.acquire()
    waiter = asyncio.create_task(bucket.acquire())
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    # If the lock were still held this would time out.
    await asyncio.wait_for(bucket.acquire(), timeout=2.0)


async def test_concurrent_acquire_counts_every_request() -> None:
    limiter = RateLimiter(rpm=60_000, rpd=50)
    await asyncio.gather(*(limiter.acquire() for _ in range(20)))
    assert limiter.used_today == 20


async def test_zero_limits_disable_limiting() -> None:
    limiter = RateLimiter(rpm=0, rpd=0)
    started = time.monotonic()
    for _ in range(100):
        await limiter.acquire()
    assert time.monotonic() - started < 0.5
    assert limiter.used_today == 100


async def test_bucket_allows_a_burst_up_to_capacity() -> None:
    bucket = TokenBucket(rate=1.0, capacity=3)
    started = time.monotonic()
    for _ in range(3):
        await bucket.acquire()
    assert time.monotonic() - started < 0.2


def test_bucket_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate=0, capacity=1)
    with pytest.raises(ValueError):
        TokenBucket(rate=1, capacity=0)

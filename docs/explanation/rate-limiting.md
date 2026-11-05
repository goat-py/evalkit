# Rate limiting

Free LLM endpoints enforce per-minute and per-day limits. EvalKit-Lite protects you from them
in three layers: a token bucket, a daily counter and retries.

## Token bucket versus `sleep`

The naive approach is `await asyncio.sleep(60 / rpm)` before every call. It is wrong with
concurrency: ten tasks sleep at once and then fire together. A **token bucket** keeps a counter
of tokens that refill at a steady rate. A call takes one token, and waits only if none is
available. Waiting happens under a lock, so waiters are served in order and requests are
spaced `60 / rpm` seconds apart.

EvalKit-Lite uses a bucket with capacity 1, so there are no bursts: at `max_rpm: 10` calls leave
at most every 6 seconds. Setting `max_rpm: 0` disables the bucket.

## RPM versus RPD

- **RPM** (requests per minute) smooths traffic. Exceeding it costs a delay.
- **RPD** (requests per day) is a hard budget. Exceeding it raises `DailyLimitExceeded` and the
  CLI exits with code 2. The counter resets when the local date changes.

The daily counter lives in memory for one run; it does not remember earlier runs. If you run the
tool several times a day, add up the calls yourself (two per question).

## `Retry-After`

When the server answers HTTP 429, `OpenRouterJudge` reads the `Retry-After` header (seconds) and
raises `RateLimitError(retry_after=...)`. `RetryingJudge` then waits exactly that long, capped at
60 seconds. Without the header it uses exponential backoff: `backoff_base ** (attempt - 1)`
seconds, so 1 s, 2 s, 4 s with the default base of 2. HTTP 5xx errors use the same backoff.

Only 429 and 5xx are retried. A bad API key, a missing model or an unreachable server fail
immediately. After `max_attempts` the original error is wrapped in `RetriesExhaustedError` and
the CLI exits with code 3.

## Cancellation safety

Evaluations run many judge calls concurrently. If one task is cancelled (for example when you
press Ctrl+C or the run aborts), cancellation must not leave the limiter in a bad state:

- The bucket lock is held with `async with`, so a cancelled waiter releases it and the next
  waiter proceeds.
- The daily counter is incremented only after the wait finishes, so a cancelled call never
  consumes daily budget.
- `RetryingJudge` re-raises `asyncio.CancelledError` immediately instead of treating it as a
  retryable error.

## Concurrency

The runner limits concurrent judge calls with a semaphore of size `judge.max_rpm` (8 when the
rate limit is off). The bucket sets the pace; the semaphore bounds how many requests are in
flight at once.

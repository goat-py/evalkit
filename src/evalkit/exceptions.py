"""Exception hierarchy for EvalKit-Lite.

Every error raised deliberately by the package derives from :class:`EvalKitError`, so callers
can catch one base class. The CLI maps a subset of these exceptions to process exit codes
(see :mod:`evalkit.cli`).
"""

from __future__ import annotations


class EvalKitError(Exception):
    """Base class for all EvalKit-Lite errors."""


class ConfigError(EvalKitError):
    """The configuration file is missing, malformed, or semantically invalid."""


class RateLimitError(EvalKitError):
    """The judge backend answered with HTTP 429 (too many requests).

    Attributes:
        retry_after: Seconds the server asked us to wait, or ``None`` if it gave no hint.
    """

    def __init__(self, message: str = "Rate limit exceeded", retry_after: float | None = None):
        """Initialize the error.

        Args:
            message: Human-readable description.
            retry_after: Seconds to wait before retrying, if the server provided it.
        """
        super().__init__(message)
        self.retry_after = retry_after


class ServerError(EvalKitError):
    """The judge backend answered with an HTTP 5xx status."""


class DailyLimitExceeded(EvalKitError):
    """The configured requests-per-day (RPD) budget has been used up."""


class RetrievalError(EvalKitError):
    """A retriever could not be built or failed while answering a query."""


class JudgeError(EvalKitError):
    """The judge backend failed in a way that retrying will not fix.

    Examples include an invalid API key, an unreachable local server, a malformed response, or
    too many failed questions in one run.
    """


class ModelNotFoundError(JudgeError):
    """The judge backend does not know the configured model (HTTP 404).

    A subclass of :class:`JudgeError`, so the CLI reports it with the judge-error exit code.
    """


class RetriesExhaustedError(EvalKitError):
    """A judge call kept failing with retryable errors until the attempt budget ran out.

    Attributes:
        last_exception: The exception raised by the final attempt.
    """

    def __init__(self, message: str, last_exception: Exception):
        """Initialize the error.

        Args:
            message: Human-readable description, usually including the attempt count.
            last_exception: The exception raised by the final attempt.
        """
        super().__init__(message)
        self.last_exception = last_exception

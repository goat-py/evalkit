"""Logging helpers: one Rich-formatted logger per module, level set by environment."""

from __future__ import annotations

import logging
import os

from rich.console import Console
from rich.logging import RichHandler

_ROOT_NAME = "evalkit"
_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _resolve_level() -> int:
    """Read ``EVALKIT_LOG_LEVEL`` and convert it to a ``logging`` level.

    Returns:
        The numeric level. Unknown values fall back to ``INFO``.
    """
    raw = os.environ.get("EVALKIT_LOG_LEVEL", "INFO").strip().upper()
    if raw not in _VALID_LEVELS:
        raw = "INFO"
    return int(getattr(logging, raw))


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes through a Rich handler.

    The handler is attached once to the ``evalkit`` root logger; children propagate to it.

    Args:
        name: Logger name, normally ``__name__``.

    Returns:
        A configured :class:`logging.Logger`.

    Example:
        >>> log = get_logger("evalkit.demo")
        >>> log.name
        'evalkit.demo'
    """
    root = logging.getLogger(_ROOT_NAME)
    if not root.handlers:
        handler = RichHandler(
            console=Console(stderr=True), show_path=False, rich_tracebacks=True, markup=False
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)
        root.propagate = False
    root.setLevel(_resolve_level())
    if name == _ROOT_NAME or name.startswith(_ROOT_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_NAME}.{name}")

"""Adapter that wraps any Python function ``(query, k) -> list[str]``."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from evalkit.exceptions import RetrievalError


class CallableRetriever:
    """Wrap a user function as a retriever.

    The function must accept ``(query: str, k: int)`` and return a list of document ids.

    Args:
        target: Import path in the form ``"package.module:function"``.

    Raises:
        RetrievalError: If ``target`` is malformed, the module cannot be imported, or the
            attribute is missing or not callable.

    Example:
        >>> CallableRetriever("json:dumps").retrieve  # doctest: +SKIP
    """

    def __init__(self, target: str) -> None:
        """Import and store the function."""
        module_name, sep, attr = target.partition(":")
        if not sep or not module_name or not attr:
            raise RetrievalError(
                f"Invalid callable target '{target}'. Use the form 'module:function', "
                "for example 'my_project.rag:retrieve'."
            )
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise RetrievalError(
                f"Cannot import module '{module_name}' for callable '{target}': {exc}. "
                "Make sure it is installed or that its directory is on PYTHONPATH."
            ) from exc
        function: Any = getattr(module, attr, None)
        if function is None or not callable(function):
            raise RetrievalError(
                f"Module '{module_name}' has no callable named '{attr}'. Check retriever.target."
            )
        self._function: Callable[[str, int], list[str]] = function
        self._target = target

    def retrieve(self, query: str, k: int) -> list[str]:
        """Call the wrapped function.

        Args:
            query: The user question.
            k: Number of ids to return at most.

        Returns:
            The ids returned by the function, truncated to ``k``.

        Raises:
            RetrievalError: If the function raises or returns something other than a list of
                strings.
        """
        try:
            result = self._function(query, k)
        except Exception as exc:
            raise RetrievalError(f"Callable '{self._target}' failed for {query!r}: {exc}") from exc
        if not isinstance(result, list) or not all(isinstance(i, str) for i in result):
            raise RetrievalError(
                f"Callable '{self._target}' must return list[str] of document ids, "
                f"got {type(result).__name__}."
            )
        return result[:k]

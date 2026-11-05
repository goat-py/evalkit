"""Retriever protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Retriever(Protocol):
    """Anything that can return ranked document ids for a query."""

    def retrieve(self, query: str, k: int) -> list[str]:
        """Return the ids of the ``k`` best documents for ``query``.

        Args:
            query: The user question.
            k: Number of ids to return at most.

        Returns:
            Document ids, best first.
        """
        ...

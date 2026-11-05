"""Retrieval metrics: hit rate@k and mean reciprocal rank."""

from __future__ import annotations


def hit_rate(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Return 1.0 if any relevant id appears in the top ``k`` results, else 0.0.

    Averaged over a dataset, this is the classic "hit rate@k" (also called recall@k with a
    single relevant document per query).

    Args:
        retrieved_ids: Ranked ids returned by the retriever, best first.
        relevant_ids: Ids that count as correct for the query.
        k: Cut-off. Only the first ``k`` retrieved ids are considered.

    Returns:
        ``1.0`` for a hit, ``0.0`` otherwise. Also ``0.0`` when ``k <= 0``, when nothing was
        retrieved, or when there are no relevant ids.

    Example:
        >>> hit_rate(["a", "b", "c"], {"c"}, k=3)
        1.0
        >>> hit_rate(["a", "b", "c"], {"c"}, k=2)
        0.0
    """
    if k <= 0 or not retrieved_ids or not relevant_ids:
        return 0.0
    return 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids[:k]) else 0.0


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Return the reciprocal rank of the first relevant result.

    Args:
        retrieved_ids: Ranked ids returned by the retriever, best first.
        relevant_ids: Ids that count as correct for the query.

    Returns:
        ``1 / rank`` of the first relevant id (rank starts at 1), or ``0.0`` when nothing
        relevant was retrieved, ``retrieved_ids`` is empty, or ``relevant_ids`` is empty.

    Example:
        >>> mrr(["a", "b", "c"], {"b"})
        0.5
        >>> mrr(["a", "b", "c"], {"z"})
        0.0
    """
    if not retrieved_ids or not relevant_ids:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0

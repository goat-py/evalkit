"""Latency statistics."""

from __future__ import annotations


def percentile(values: list[float], p: float) -> float:
    """Return the ``p``-th percentile using linear interpolation.

    Args:
        values: Samples in any order.
        p: Percentile between 0 and 100. Values outside the range are clamped.

    Returns:
        The interpolated percentile, or ``0.0`` for an empty list.

    Example:
        >>> percentile([1.0, 2.0, 3.0, 4.0], 50)
        2.5
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    p = min(max(p, 0.0), 100.0)
    position = (len(ordered) - 1) * p / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def latency_stats(values: list[float]) -> dict[str, float]:
    """Summarize latency samples.

    Args:
        values: Latencies in any unit (EvalKit-Lite uses milliseconds).

    Returns:
        A dict with keys ``p50``, ``p95``, ``mean`` and ``max``. All zeros for an empty list.

    Example:
        >>> latency_stats([10.0, 20.0, 30.0])["mean"]
        20.0
    """
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "mean": sum(values) / len(values),
        "max": max(values),
    }

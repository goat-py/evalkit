"""Tests for retrieval, faithfulness-parsing and latency metrics."""

from __future__ import annotations

import logging

import pytest

from evalkit.metrics import (
    hit_rate,
    latency_stats,
    measure_faithfulness,
    mrr,
    parse_faithfulness_response,
    percentile,
)
from evalkit.metrics.faithfulness import logger as faithfulness_logger


def test_hit_rate_hit_inside_k() -> None:
    assert hit_rate(["a", "b", "c"], {"c"}, k=3) == 1.0


def test_hit_rate_hit_outside_k() -> None:
    assert hit_rate(["a", "b", "c"], {"c"}, k=2) == 0.0


def test_hit_rate_k_zero_and_negative() -> None:
    assert hit_rate(["a"], {"a"}, k=0) == 0.0
    assert hit_rate(["a"], {"a"}, k=-1) == 0.0


def test_hit_rate_empty_inputs() -> None:
    assert hit_rate([], {"a"}, k=3) == 0.0
    assert hit_rate(["a"], set(), k=3) == 0.0


def test_hit_rate_multiple_relevant() -> None:
    assert hit_rate(["x", "b"], {"a", "b"}, k=2) == 1.0


def test_mrr_first_position() -> None:
    assert mrr(["a", "b"], {"a"}) == 1.0


def test_mrr_third_position() -> None:
    assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)


def test_mrr_uses_first_relevant_only() -> None:
    assert mrr(["x", "a", "b"], {"a", "b"}) == 0.5


def test_mrr_no_hit_and_empty() -> None:
    assert mrr(["x", "y"], {"a"}) == 0.0
    assert mrr([], {"a"}) == 0.0
    assert mrr(["a"], set()) == 0.0


def test_parse_score_line() -> None:
    assert parse_faithfulness_response("FAITHFUL: yes\nSCORE: 0.85") == 0.85


def test_parse_score_is_case_insensitive_and_accepts_leading_dot() -> None:
    assert parse_faithfulness_response("faithful: no\nscore: .25") == 0.25


def test_parse_score_is_clamped() -> None:
    assert parse_faithfulness_response("SCORE: 1.5") == 1.0


def test_parse_verdict_only() -> None:
    assert parse_faithfulness_response("FAITHFUL: yes") == 1.0
    assert parse_faithfulness_response("FAITHFUL: no") == 0.0


def test_parse_garbage_returns_zero_and_warns(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(faithfulness_logger.parent, "propagate", True)  # type: ignore[union-attr]
    with caplog.at_level(logging.WARNING):
        assert parse_faithfulness_response("I think it is mostly fine.") == 0.0
    assert "Could not parse" in caplog.text


def test_percentile_empty_and_single() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([7.0], 95) == 7.0


def test_percentile_interpolates() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == pytest.approx(48.0)


def test_percentile_handles_unsorted_input_and_bounds() -> None:
    values = [30.0, 10.0, 20.0]
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 30.0
    assert percentile(values, 250) == 30.0
    assert percentile(values, -5) == 10.0


def test_latency_stats_basic() -> None:
    stats = latency_stats([10.0, 20.0, 30.0])
    assert stats == {"p50": 20.0, "p95": pytest.approx(29.0), "mean": 20.0, "max": 30.0}


def test_latency_stats_empty() -> None:
    assert latency_stats([]) == {"p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}


async def test_measure_faithfulness_uses_judge(mock_judge) -> None:  # type: ignore[no-untyped-def]
    score = await measure_faithfulness(mock_judge, "q?", "a.", "ctx")
    assert score == 1.0
    assert "q?" in mock_judge.calls[0] and "ctx" in mock_judge.calls[0]

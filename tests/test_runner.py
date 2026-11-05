"""Tests for the evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalkit.config import EvalConfig
from evalkit.exceptions import ConfigError, DailyLimitExceeded, JudgeError
from evalkit.judges import MockJudge
from evalkit.runner import ScoreReport, gather_with_limit, run
from tests.conftest import BadRetriever, FlakyRetriever, GoodRetriever


async def test_happy_path_candidate_beats_baseline(sample_config: EvalConfig) -> None:
    report = await run(sample_config)
    assert report.failed_questions == []
    assert report.baseline["hit_rate"] == pytest.approx(0.3)
    assert report.candidate["hit_rate"] == 1.0
    assert report.delta["hit_rate"] == pytest.approx(0.7)
    assert report.candidate["mrr"] == 1.0
    assert report.candidate["faithfulness"] == 1.0
    assert report.candidate["latency_p50"] >= 0.0
    assert report.metadata["n_scored"] == 10
    assert len(report.metadata["per_question"]) == 10


async def test_partial_failure_below_threshold(
    sample_config: EvalConfig, mock_judge: MockJudge
) -> None:
    flaky = FlakyRetriever({"question 4"})  # 1 of 10 = 10%
    report = await run(sample_config, judge=mock_judge, candidate=flaky)
    assert [f["query"] for f in report.failed_questions] == ["question 4"]
    assert "index exploded" in report.failed_questions[0]["error"]
    assert report.metadata["n_scored"] == 9


async def test_abort_above_threshold(sample_config: EvalConfig, mock_judge: MockJudge) -> None:
    flaky = FlakyRetriever({"question 1", "question 2", "question 3"})  # 30%
    with pytest.raises(JudgeError, match="3 of 10 questions failed"):
        await run(sample_config, judge=mock_judge, candidate=flaky)


async def test_judge_failures_are_recorded(sample_config: EvalConfig) -> None:
    class OneBadPrompt:
        async def judge(self, prompt: str) -> str:
            if "question 2" in prompt:
                raise JudgeError("boom")
            return "SCORE: 1.0"

    report = await run(sample_config, judge=OneBadPrompt())
    assert len(report.failed_questions) == 1
    assert report.failed_questions[0]["error"].startswith("faithfulness:")


async def test_daily_limit_aborts_immediately(sample_config: EvalConfig) -> None:
    class Exhausted:
        async def judge(self, prompt: str) -> str:
            raise DailyLimitExceeded("spent")

    with pytest.raises(DailyLimitExceeded):
        await run(sample_config, judge=Exhausted())


async def test_faithfulness_can_be_disabled(sample_config: EvalConfig) -> None:
    sample_config.metrics.faithfulness = False
    report = await run(sample_config, baseline=BadRetriever(), candidate=GoodRetriever())
    assert "faithfulness" not in report.candidate
    assert report.metadata["judge_provider"] is None


async def test_empty_dataset_raises_config_error(sample_config: EvalConfig, tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    sample_config.dataset.path = str(empty)
    with pytest.raises(ConfigError, match="has no questions"):
        await run(sample_config)


async def test_malformed_dataset_row(sample_config: EvalConfig, tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"query": "x"}\n', encoding="utf-8")
    sample_config.dataset.path = str(bad)
    with pytest.raises(ConfigError, match="relevant_ids"):
        await run(sample_config)


async def test_to_dict_shape(sample_config: EvalConfig, mock_judge: MockJudge) -> None:
    flaky = FlakyRetriever({"question 4"})
    report = await run(sample_config, judge=mock_judge, candidate=flaky)
    data = report.to_dict()
    assert set(data) == {"baseline", "candidate", "delta", "failed_questions", "metadata"}
    assert data["failed_questions"] == [
        {"query": "question 4", "error": data["failed_questions"][0]["error"]}
    ]
    json.dumps(data)  # must be serializable


def test_score_report_to_dict_stringifies_failures() -> None:
    report = ScoreReport({}, {}, {}, failed_questions=[{"query": "q", "error": "e"}])
    assert report.to_dict()["failed_questions"] == [{"query": "q", "error": "e"}]


async def test_gather_with_limit_bounds_concurrency() -> None:
    import asyncio

    running = 0
    peak = 0

    async def work(n: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return n

    results = await gather_with_limit([work(n) for n in range(10)], limit=3)
    assert results == list(range(10))
    assert peak <= 3


async def test_gather_with_limit_rejects_bad_limit() -> None:
    with pytest.raises(ValueError):
        await gather_with_limit([], limit=0)

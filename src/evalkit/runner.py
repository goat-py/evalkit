"""Run a baseline-versus-candidate comparison and collect the scores."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Awaitable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from evalkit import __version__
from evalkit.adapters import Retriever, build_retriever
from evalkit.config import EvalConfig, RetrieverConfig
from evalkit.exceptions import ConfigError, DailyLimitExceeded, JudgeError, RetrievalError
from evalkit.judges import JudgeLLM, build_judge
from evalkit.logging import get_logger
from evalkit.metrics import hit_rate, latency_stats, measure_faithfulness, mrr

logger = get_logger(__name__)

T = TypeVar("T")

MAX_FAILURE_RATIO = 0.2
DEFAULT_CONCURRENCY = 8
SIDES = ("baseline", "candidate")


@dataclass
class ScoreReport:
    """Aggregated scores of one comparison run.

    Attributes:
        baseline: Metric name to value for the baseline retriever.
        candidate: Metric name to value for the candidate retriever.
        delta: ``candidate - baseline`` per metric.
        failed_questions: Questions that could not be scored, as ``{"query", "error"}`` dicts.
        metadata: Run details. ``metadata["per_question"]`` holds one record per scored
            question with ``baseline`` and ``candidate`` sub-dicts.
    """

    baseline: dict[str, float]
    candidate: dict[str, float]
    delta: dict[str, float]
    failed_questions: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation.

        Returns:
            A dict with ``baseline``, ``candidate``, ``delta``, ``failed_questions`` (a list of
            ``{"query": str, "error": str}``) and ``metadata``.
        """
        return {
            "baseline": dict(self.baseline),
            "candidate": dict(self.candidate),
            "delta": dict(self.delta),
            "failed_questions": [
                {"query": str(item["query"]), "error": str(item["error"])}
                for item in self.failed_questions
            ],
            "metadata": self.metadata,
        }


async def gather_with_limit(coros: list[Awaitable[T]], limit: int) -> list[T]:
    """Await ``coros`` concurrently, at most ``limit`` at a time.

    Results keep the input order. If any coroutine raises, the remaining ones are cancelled and
    the first exception propagates.

    Args:
        coros: Awaitables to run.
        limit: Maximum number running at once. Must be at least 1.

    Returns:
        The results in input order.

    Raises:
        ValueError: If ``limit`` is less than 1.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    semaphore = asyncio.Semaphore(limit)

    async def _guarded(awaitable: Awaitable[T]) -> T:
        async with semaphore:
            return await awaitable

    tasks = [asyncio.ensure_future(_guarded(c)) for c in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Coroutines that never got the semaphore were never awaited; close them so Python does
        # not emit "coroutine ... was never awaited" warnings. Closing a finished one is a no-op.
        for coro in coros:
            if inspect.iscoroutine(coro):
                coro.close()
        raise


def load_jsonl(path: str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts.

    Args:
        path: File path. Blank lines are skipped.

    Returns:
        One dict per non-blank line.

    Raises:
        ConfigError: If the file cannot be read or a line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigError(f"Cannot read '{path}': {exc}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"'{path}' line {number} is not valid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ConfigError(f"'{path}' line {number} must be a JSON object.")
        rows.append(row)
    return rows


def _validate_dataset(rows: list[dict[str, Any]], path: str) -> None:
    """Check that every dataset row has the fields the metrics need.

    Args:
        rows: Parsed dataset rows.
        path: Dataset path, used in error messages.

    Raises:
        ConfigError: If a row lacks ``query`` or ``relevant_ids``.
    """
    for number, row in enumerate(rows, start=1):
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ConfigError(f"'{path}' row {number} needs a non-empty string 'query'.")
        ids = row.get("relevant_ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ConfigError(f"'{path}' row {number} needs 'relevant_ids' as a list of strings.")


def _build_context(doc_ids: list[str], corpus: dict[str, str]) -> str:
    """Join the text of retrieved documents into one context block.

    Args:
        doc_ids: Retrieved ids, best first.
        corpus: Mapping of document id to text.

    Returns:
        The concatenated text. Ids missing from the corpus are skipped with a warning.
    """
    parts: list[str] = []
    for doc_id in doc_ids:
        text = corpus.get(doc_id)
        if text is None:
            logger.warning("Retrieved id '%s' is not in the corpus; skipping it.", doc_id)
            continue
        parts.append(f"[{doc_id}] {text}")
    return "\n\n".join(parts)


def _build(retriever_config: RetrieverConfig) -> Retriever:
    """Build a retriever, reporting failures as configuration problems.

    Args:
        retriever_config: The retriever settings.

    Returns:
        The retriever.

    Raises:
        ConfigError: If the retriever cannot be built (missing index, bad import path, ...).
    """
    try:
        return build_retriever(retriever_config)
    except RetrievalError as exc:
        raise ConfigError(f"Cannot build retriever '{retriever_config.name}': {exc}") from exc


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean, or 0.0 for an empty list."""
    return sum(values) / len(values) if values else 0.0


def _summarize(records: list[dict[str, float]], with_faithfulness: bool) -> dict[str, float]:
    """Aggregate per-question records into report metrics.

    Args:
        records: One metrics dict per scored question for one retriever.
        with_faithfulness: Whether to include the faithfulness mean.

    Returns:
        Metric name to value.
    """
    stats = latency_stats([r["latency_ms"] for r in records])
    summary = {
        "hit_rate": _mean([r["hit_rate"] for r in records]),
        "mrr": _mean([r["mrr"] for r in records]),
    }
    if with_faithfulness:
        summary["faithfulness"] = _mean([r["faithfulness"] for r in records])
    summary["latency_p50"] = stats["p50"]
    summary["latency_p95"] = stats["p95"]
    return summary


def _retrieve_timed(retriever: Retriever, query: str, k: int) -> tuple[list[str], float]:
    """Call a retriever and measure how long it took.

    Args:
        retriever: The retriever to call.
        query: The user question.
        k: Number of ids to request.

    Returns:
        The retrieved ids and the elapsed time in milliseconds.
    """
    started = time.perf_counter()
    ids = retriever.retrieve(query, k)
    return ids, (time.perf_counter() - started) * 1000.0


async def run(
    config: EvalConfig,
    *,
    judge: JudgeLLM | None = None,
    baseline: Retriever | None = None,
    candidate: Retriever | None = None,
) -> ScoreReport:
    """Evaluate the baseline and candidate retrievers on the dataset.

    Retrieval is synchronous (and timed); faithfulness calls are asynchronous, limited by a
    semaphore of ``judge.max_rpm`` (or 8 when the rate limit is disabled). The "answer" that
    gets judged is the reference ``answer`` field of each dataset row; faithfulness therefore
    measures how well each retriever's context supports that answer.

    A question that fails is logged at WARNING and recorded in ``failed_questions``. If more
    than 20% of the questions fail, the run aborts. A spent daily judge budget aborts at once.

    Args:
        config: Validated configuration.
        judge: Optional judge override (used by tests). Built from ``config.judge`` otherwise.
        baseline: Optional baseline retriever override. Built from ``config.baseline`` otherwise.
        candidate: Optional candidate retriever override.

    Returns:
        The aggregated report.

    Raises:
        ConfigError: If the dataset or corpus is empty or malformed.
        DailyLimitExceeded: If the daily judge budget runs out mid-run.
        JudgeError: If more than 20% of the questions fail.
    """
    rows = load_jsonl(config.dataset.path)
    if config.dataset.limit is not None:
        rows = rows[: config.dataset.limit]
    if not rows:
        raise ConfigError(
            f"Dataset file '{config.dataset.path}' has no questions. Add at least one JSONL row."
        )
    _validate_dataset(rows, config.dataset.path)

    k = config.metrics.k
    with_faithfulness = config.metrics.faithfulness
    corpus: dict[str, str] = {}
    active_judge: JudgeLLM | None = None
    if with_faithfulness:
        assert config.dataset.corpus_path is not None  # guaranteed by EvalConfig validation
        corpus = {
            str(row["id"]): str(row["text"]) for row in load_jsonl(config.dataset.corpus_path)
        }
        active_judge = judge if judge is not None else build_judge(config.judge)
    retrievers = {
        "baseline": baseline if baseline is not None else _build(config.baseline),
        "candidate": candidate if candidate is not None else _build(config.candidate),
    }

    # Phase 1: synchronous, timed retrieval.
    failures: dict[int, str] = {}
    retrieved: dict[int, dict[str, tuple[list[str], float]]] = {}
    for index, row in enumerate(rows):
        try:
            retrieved[index] = {
                side: _retrieve_timed(retrievers[side], row["query"], k) for side in SIDES
            }
        except Exception as exc:
            logger.warning("Retrieval failed for %r: %s", row["query"], exc)
            failures[index] = f"retrieval: {exc}"

    # Phase 2: asynchronous faithfulness.
    faithfulness: dict[tuple[int, str], float] = {}
    if with_faithfulness:
        limit = config.judge.max_rpm if config.judge.max_rpm > 0 else DEFAULT_CONCURRENCY
        calls = len(retrieved) * len(SIDES)
        if config.judge.max_rpm > 0:
            logger.info(
                "Judging %d answers at %d requests/minute: about %.1f minutes. Please wait.",
                calls,
                config.judge.max_rpm,
                calls / config.judge.max_rpm,
            )
        else:
            logger.info("Judging %d answers with no rate limit.", calls)

        async def _score(index: int, side: str) -> tuple[int, str, float | Exception]:
            row = rows[index]
            context = _build_context(retrieved[index][side][0], corpus)
            if not context:
                logger.warning(
                    "No retrieved document text for %r (%s); faithfulness scored as 0.0.",
                    row["query"],
                    side,
                )
                return index, side, 0.0
            try:
                assert active_judge is not None
                value = await measure_faithfulness(
                    active_judge, row["query"], str(row.get("answer", "")), context
                )
            except DailyLimitExceeded:
                raise
            except Exception as exc:
                return index, side, exc
            return index, side, value

        outcomes = await gather_with_limit(
            [_score(i, side) for i in sorted(retrieved) for side in SIDES], limit
        )
        for index, side, outcome in outcomes:
            if isinstance(outcome, Exception):
                logger.warning("Faithfulness failed for %r: %s", rows[index]["query"], outcome)
                failures.setdefault(index, f"faithfulness: {outcome}")
            else:
                faithfulness[(index, side)] = outcome

    failed_questions = [
        {"query": str(rows[i]["query"]), "error": failures[i]} for i in sorted(failures)
    ]
    if len(failed_questions) / len(rows) > MAX_FAILURE_RATIO:
        raise JudgeError(
            f"{len(failed_questions)} of {len(rows)} questions failed "
            f"(limit {MAX_FAILURE_RATIO:.0%}). First error: {failed_questions[0]['error']}. "
            "Fix the retriever or judge setup and run again."
        )

    # Phase 3: aggregate the questions that succeeded on both sides.
    per_question: list[dict[str, Any]] = []
    side_records: dict[str, list[dict[str, float]]] = {side: [] for side in SIDES}
    for index, row in enumerate(rows):
        if index in failures:
            continue
        relevant = set(row["relevant_ids"])
        entry: dict[str, Any] = {"query": row["query"]}
        for side in SIDES:
            ids, latency_ms = retrieved[index][side]
            record = {
                "hit_rate": hit_rate(ids, relevant, k),
                "mrr": mrr(ids[:k], relevant),
                "latency_ms": latency_ms,
            }
            if with_faithfulness:
                record["faithfulness"] = faithfulness[(index, side)]
            side_records[side].append(record)
            entry[side] = {**record, "retrieved_ids": ids}
        per_question.append(entry)

    baseline_scores = _summarize(side_records["baseline"], with_faithfulness)
    candidate_scores = _summarize(side_records["candidate"], with_faithfulness)
    delta = {name: candidate_scores[name] - baseline_scores[name] for name in baseline_scores}
    metadata: dict[str, Any] = {
        "name": config.name,
        "evalkit_version": __version__,
        "baseline_name": config.baseline.name,
        "candidate_name": config.candidate.name,
        "k": k,
        "n_questions": len(rows),
        "n_scored": len(per_question),
        "n_failed": len(failed_questions),
        "faithfulness_enabled": with_faithfulness,
        "judge_provider": config.judge.provider if with_faithfulness else None,
        "judge_model": config.judge.model if with_faithfulness else None,
        "verdict_tolerance": config.metrics.verdict_tolerance,
        "per_question": per_question,
    }
    return ScoreReport(
        baseline=baseline_scores,
        candidate=candidate_scores,
        delta=delta,
        failed_questions=failed_questions,
        metadata=metadata,
    )

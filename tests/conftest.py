"""Shared fixtures and tiny retrievers for the test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalkit.config import (
    DatasetConfig,
    EvalConfig,
    JudgeConfig,
    MetricsConfig,
    RetrieverConfig,
)
from evalkit.judges import MockJudge

N_DOCS = 10
ALL_IDS = [f"doc_{n:02d}" for n in range(1, N_DOCS + 1)]


def retrieve_good(query: str, k: int) -> list[str]:
    """Return the relevant document first. Queries look like 'question 7'."""
    target = f"doc_{int(query.split()[-1]):02d}"
    return ([target] + [i for i in ALL_IDS if i != target])[:k]


def retrieve_bad(query: str, k: int) -> list[str]:
    """Return ids in descending order regardless of the query."""
    return sorted(ALL_IDS, reverse=True)[:k]


class FlakyRetriever:
    """Retriever that raises for selected queries and otherwise behaves like retrieve_good."""

    def __init__(self, fail_on: set[str]) -> None:
        """Remember which queries should fail."""
        self.fail_on = fail_on

    def retrieve(self, query: str, k: int) -> list[str]:
        """Return good results or raise RuntimeError."""
        if query in self.fail_on:
            raise RuntimeError("index exploded")
        return retrieve_good(query, k)


class GoodRetriever:
    """Object wrapper around retrieve_good."""

    def retrieve(self, query: str, k: int) -> list[str]:
        """Return the relevant document first."""
        return retrieve_good(query, k)


class BadRetriever:
    """Object wrapper around retrieve_bad."""

    def retrieve(self, query: str, k: int) -> list[str]:
        """Return ids in descending order."""
        return retrieve_bad(query, k)


@pytest.fixture
def mock_judge() -> MockJudge:
    """A judge that always answers 'FAITHFUL: yes / SCORE: 1.0'."""
    return MockJudge()


@pytest.fixture
def sample_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Write a 10-question dataset and its corpus; return (dataset_path, corpus_path)."""
    corpus = tmp_path / "corpus.jsonl"
    dataset = tmp_path / "qa.jsonl"
    corpus.write_text(
        "\n".join(json.dumps({"id": doc_id, "text": f"Text of {doc_id}."}) for doc_id in ALL_IDS)
        + "\n",
        encoding="utf-8",
    )
    dataset.write_text(
        "\n".join(
            json.dumps(
                {
                    "query": f"question {n}",
                    "relevant_ids": [f"doc_{n:02d}"],
                    "answer": f"Answer {n}.",
                }
            )
            for n in range(1, N_DOCS + 1)
        )
        + "\n",
        encoding="utf-8",
    )
    return dataset, corpus


@pytest.fixture
def sample_config(sample_dataset: tuple[Path, Path]) -> EvalConfig:
    """Config comparing the bad (baseline) and good (candidate) callable retrievers."""
    dataset, corpus = sample_dataset
    return EvalConfig(
        name="test run",
        dataset=DatasetConfig(path=str(dataset), corpus_path=str(corpus)),
        baseline=RetrieverConfig(
            name="bad", adapter="callable", target="tests.conftest:retrieve_bad"
        ),
        candidate=RetrieverConfig(
            name="good", adapter="callable", target="tests.conftest:retrieve_good"
        ),
        judge=JudgeConfig(provider="mock", max_rpm=0, max_rpd=0),
        metrics=MetricsConfig(k=3),
    )

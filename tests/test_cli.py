"""Tests for the command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalkit import __version__
from evalkit.cli import app
from evalkit.exceptions import DailyLimitExceeded, JudgeError, RetriesExhaustedError

runner = CliRunner()


@pytest.fixture
def mock_config(sample_dataset: tuple[Path, Path], tmp_path: Path) -> Path:
    dataset, corpus = sample_dataset
    path = tmp_path / "eval.yaml"
    path.write_text(
        f"""
name: cli test
dataset:
  path: {dataset}
  corpus_path: {corpus}
baseline:
  name: bad
  adapter: callable
  target: tests.conftest:retrieve_bad
candidate:
  name: good
  adapter: callable
  target: tests.conftest:retrieve_good
judge:
  provider: mock
  max_rpm: 0
  max_rpd: 0
""",
        encoding="utf-8",
    )
    return path


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"evalkit {__version__}" in result.stdout


def test_run_with_mock_config_prints_table(mock_config: Path) -> None:
    result = runner.invoke(app, ["run", "--config", str(mock_config)])
    assert result.exit_code == 0, result.output
    assert "Hit rate@3" in result.stdout
    assert "Faithfulness" in result.stdout
    assert "Worst cases" in result.stdout
    assert "better" in result.stdout


def test_invalid_config_exits_with_code_1(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--config", str(tmp_path / "missing.yaml")])
    assert result.exit_code == 1
    assert "Config error" in result.output


def test_json_output_shape(mock_config: Path) -> None:
    result = runner.invoke(app, ["run", "--config", str(mock_config), "--output", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert set(data) == {"baseline", "candidate", "delta", "failed_questions", "metadata"}
    assert data["candidate"]["hit_rate"] == 1.0


def test_html_output_writes_file(mock_config: Path, tmp_path: Path) -> None:
    target = tmp_path / "out.html"
    result = runner.invoke(
        app, ["run", "-c", str(mock_config), "-o", "html", "--html-path", str(target)]
    )
    assert result.exit_code == 0, result.output
    page = target.read_text(encoding="utf-8")
    assert "<table" in page and "Hit rate@3" in page and "good" in page


def test_html_output_with_bundled_template(mock_config: Path, tmp_path: Path) -> None:
    template = Path(__file__).resolve().parent.parent / "examples/templates/report.html"
    target = tmp_path / "styled.html"
    result = runner.invoke(
        app,
        [
            "run", "-c", str(mock_config), "-o", "html",
            "--html-path", str(target), "--template", str(template),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Worst cases per metric" in target.read_text(encoding="utf-8")


def test_html_write_failure_exits_with_code_1(mock_config: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "-c",
            str(mock_config),
            "-o",
            "html",
            "--html-path",
            str(tmp_path / "no" / "x.html"),
        ],  # fmt: skip
    )
    assert result.exit_code == 1
    assert "Cannot write HTML report" in result.output


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (DailyLimitExceeded("spent"), 2),
        (RetriesExhaustedError("gave up", last_exception=RuntimeError("x")), 3),
        (JudgeError("bad key"), 4),
    ],
)
def test_exception_to_exit_code_mapping(
    mock_config: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, code: int
) -> None:
    async def boom(config: object) -> None:
        raise error

    monkeypatch.setattr("evalkit.cli.run_evaluation", boom)
    result = runner.invoke(app, ["run", "--config", str(mock_config)])
    assert result.exit_code == code

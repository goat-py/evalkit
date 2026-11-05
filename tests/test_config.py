"""Tests for configuration loading and the bundled example data."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from evalkit.config import load_config
from evalkit.exceptions import ConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent


def write_config(tmp_path: Path, dataset: Path, corpus: Path, judge: str = "") -> Path:
    path = tmp_path / "eval.yaml"
    path.write_text(
        f"""
dataset:
  path: {dataset}
  corpus_path: {corpus}
baseline:
  name: a
  adapter: callable
  target: tests.conftest:retrieve_bad
candidate:
  name: b
  adapter: callable
  target: tests.conftest:retrieve_good
judge:
  provider: mock
{judge}
""",
        encoding="utf-8",
    )
    return path


def test_valid_config(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    cfg = load_config(str(write_config(tmp_path, dataset, corpus)))
    assert cfg.baseline.name == "a"
    assert cfg.metrics.k == 3
    assert cfg.judge.model == "nvidia/nemotron-3-super-120b-a12b:free"


def test_ollama_default_model(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    path = write_config(tmp_path, dataset, corpus).read_text().replace("mock", "ollama")
    (tmp_path / "o.yaml").write_text(path, encoding="utf-8")
    assert load_config(str(tmp_path / "o.yaml")).judge.model == "llama3.2"


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(str(tmp_path / "nope.yaml"))


def test_invalid_provider(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    path = write_config(tmp_path, dataset, corpus).read_text().replace("mock", "gpt-cloud")
    (tmp_path / "bad.yaml").write_text(path, encoding="utf-8")
    with pytest.raises(ConfigError, match="judge.provider"):
        load_config(str(tmp_path / "bad.yaml"))


def test_max_rpm_warning_for_openrouter(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    text = write_config(tmp_path, dataset, corpus, "  max_rpm: 50").read_text()
    path = tmp_path / "fast.yaml"
    path.write_text(text.replace("provider: mock", "provider: openrouter"), encoding="utf-8")
    with pytest.warns(UserWarning, match="max_rpm=50"):
        load_config(str(path))


def test_no_warning_for_ollama_high_rpm(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    text = write_config(tmp_path, dataset, corpus, "  max_rpm: 50").read_text()
    path = tmp_path / "local.yaml"
    path.write_text(text.replace("provider: mock", "provider: ollama"), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_config(str(path))


def test_unknown_field_rejected(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    path = write_config(tmp_path, dataset, corpus, "  max_rmp: 5")
    with pytest.raises(ConfigError, match="max_rmp"):
        load_config(str(path))


def test_yaml_parse_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("dataset: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(str(path))


def test_non_mapping_yaml(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML mapping"):
        load_config(str(path))


def test_missing_dataset_file(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    _, corpus = sample_dataset
    path = write_config(tmp_path, tmp_path / "missing.jsonl", corpus)
    with pytest.raises(ConfigError, match="Dataset file .* not found. Check dataset.path"):
        load_config(str(path))


def test_faithfulness_requires_corpus(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    text = write_config(tmp_path, dataset, corpus).read_text()
    text = text.replace(f"  corpus_path: {corpus}\n", "")
    path = tmp_path / "nocorpus.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="corpus_path"):
        load_config(str(path))


def test_chroma_adapter_requires_path(sample_dataset: tuple[Path, Path], tmp_path: Path) -> None:
    dataset, corpus = sample_dataset
    text = write_config(tmp_path, dataset, corpus).read_text()
    text = text.replace(
        "adapter: callable\n  target: tests.conftest:retrieve_bad", "adapter: chroma"
    )
    path = tmp_path / "chroma.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="needs 'path'"):
        load_config(str(path))


def test_example_qa_ids_exist_in_corpus() -> None:
    corpus_ids = {
        json.loads(line)["id"]
        for line in (REPO_ROOT / "examples/corpus.jsonl").read_text().splitlines()
        if line.strip()
    }
    rows = [
        json.loads(line)
        for line in (REPO_ROOT / "examples/qa-demo.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(corpus_ids) == 30
    assert len(rows) == 12
    for row in rows:
        assert set(row["relevant_ids"]) <= corpus_ids, row["query"]


@pytest.mark.parametrize("name", ["eval-demo.yaml", "eval-demo-ollama.yaml"])
def test_example_configs_are_valid(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    cfg = load_config(f"examples/{name}")
    assert cfg.dataset.path == "examples/qa-demo.jsonl"
    expected = "ollama" if "ollama" in name else "openrouter"
    assert cfg.judge.provider == expected

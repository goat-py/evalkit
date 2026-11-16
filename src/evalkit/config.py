"""Configuration models and YAML loading.

A config describes a dataset, two retrievers (baseline and candidate), a judge and the metrics
to compute. Unknown keys are rejected so typos fail loudly.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evalkit.exceptions import ConfigError

DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OLLAMA_MODEL = "llama3.2"
OPENROUTER_RPM_WARNING_THRESHOLD = 20


class _Strict(BaseModel):
    """Base model that forbids unknown fields."""

    model_config = ConfigDict(extra="forbid")


class DatasetConfig(_Strict):
    """Where the evaluation questions and the document corpus live."""

    path: str = Field(description="Path to a JSONL file of {query, relevant_ids, answer} rows.")
    corpus_path: str | None = Field(
        default=None,
        description="Path to a JSONL file of {id, text} rows. Required when faithfulness is on.",
    )
    limit: int | None = Field(
        default=None, ge=1, description="Only use the first N questions (handy for smoke tests)."
    )


class RetrieverConfig(_Strict):
    """How to build one retriever (baseline or candidate)."""

    name: str = Field(description="Label shown in reports, for example 'chunk-256'.")
    adapter: Literal["chroma", "faiss", "callable"] = Field(
        description="Retriever type: chroma, faiss, or callable."
    )
    path: str | None = Field(
        default=None,
        description="Chroma persist directory or FAISS index directory (chroma and faiss).",
    )
    collection: str = Field(default="docs", description="Chroma collection name (chroma only).")
    target: str | None = Field(
        default=None, description="Import path 'module:function' (callable only)."
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="fastembed model used to embed queries (faiss only).",
    )

    @model_validator(mode="after")
    def _check_adapter_fields(self) -> RetrieverConfig:
        """Ensure the fields required by the chosen adapter are present.

        Returns:
            The validated model.

        Raises:
            ValueError: If a required field is missing for the adapter.
        """
        if self.adapter in ("chroma", "faiss") and not self.path:
            raise ValueError(
                f"Retriever '{self.name}' uses adapter '{self.adapter}' and needs 'path'. "
                "Set retriever.path to the index directory."
            )
        if self.adapter == "callable" and not self.target:
            raise ValueError(
                f"Retriever '{self.name}' uses adapter 'callable' and needs 'target' "
                "in the form 'module:function'."
            )
        return self


class JudgeConfig(_Strict):
    """Which LLM judges faithfulness and how fast we may call it."""

    provider: Literal["openrouter", "ollama", "mock"] = Field(
        default="openrouter", description="Judge backend: openrouter, ollama, or mock (tests)."
    )
    model: str | None = Field(
        default=None, description="Model name. Defaults depend on the provider."
    )
    api_key_env: str = Field(
        default="OPENROUTER_API_KEY",
        description="Environment variable that holds the OpenRouter API key.",
    )
    base_url: str | None = Field(
        default=None, description="Override the backend base URL (OpenRouter or Ollama)."
    )
    max_rpm: int = Field(
        default=10, ge=0, description="Requests per minute; also the concurrency limit. 0 = off."
    )
    max_rpd: int = Field(
        default=50, ge=0, description="Requests per day. 0 disables the daily cap."
    )
    max_attempts: int = Field(default=4, ge=1, description="Attempts per judge call (retries + 1).")
    backoff_base: float = Field(
        default=2.0, gt=0, description="Base of the exponential backoff, in seconds."
    )
    timeout: float = Field(default=60.0, gt=0, description="HTTP timeout per request, seconds.")

    @model_validator(mode="after")
    def _fill_defaults_and_warn(self) -> JudgeConfig:
        """Fill the default model and warn about aggressive OpenRouter rate settings.

        Returns:
            The validated model.
        """
        if self.model is None:
            if self.provider == "ollama":
                self.model = DEFAULT_OLLAMA_MODEL
            else:
                self.model = DEFAULT_OPENROUTER_MODEL
        if self.provider == "openrouter" and self.max_rpm > OPENROUTER_RPM_WARNING_THRESHOLD:
            warnings.warn(
                f"judge.max_rpm={self.max_rpm} is above {OPENROUTER_RPM_WARNING_THRESHOLD}, the "
                "OpenRouter free-tier limit. Expect HTTP 429 responses; lower judge.max_rpm.",
                UserWarning,
                stacklevel=2,
            )
        return self


class MetricsConfig(_Strict):
    """Which metrics to compute."""

    k: int = Field(default=3, ge=1, description="Cut-off for hit rate@k, MRR@k and context size.")
    faithfulness: bool = Field(
        default=True, description="Run the LLM-as-judge faithfulness metric."
    )
    verdict_tolerance: float = Field(
        default=0.01,
        ge=0,
        description="Absolute delta below which a metric is reported as 'same'.",
    )


class EvalConfig(_Strict):
    """Top-level configuration of one comparison run."""

    name: str = Field(default="evalkit run", description="Title shown in reports.")
    dataset: DatasetConfig = Field(description="Dataset and corpus locations.")
    baseline: RetrieverConfig = Field(description="The reference retriever.")
    candidate: RetrieverConfig = Field(description="The retriever under test.")
    judge: JudgeConfig = Field(default_factory=JudgeConfig, description="Judge settings.")
    metrics: MetricsConfig = Field(default_factory=MetricsConfig, description="Metric settings.")

    @model_validator(mode="after")
    def _check_files(self) -> EvalConfig:
        """Verify that the dataset (and corpus, when needed) files exist.

        Returns:
            The validated model.

        Raises:
            ConfigError: If a required file is missing.
        """
        if not Path(self.dataset.path).is_file():
            raise ConfigError(
                f"Dataset file '{self.dataset.path}' not found. Check dataset.path in your config."
            )
        if self.metrics.faithfulness:
            if self.dataset.corpus_path is None:
                raise ConfigError(
                    "Faithfulness needs document text. Set dataset.corpus_path, "
                    "or set metrics.faithfulness: false."
                )
            if not Path(self.dataset.corpus_path).is_file():
                raise ConfigError(
                    f"Corpus file '{self.dataset.corpus_path}' not found. "
                    "Check dataset.corpus_path in your config."
                )
        return self


def load_config(path: str) -> EvalConfig:
    """Load and validate a YAML config file.

    Relative paths inside the file are resolved against the current working directory.

    Args:
        path: Path to the YAML file.

    Returns:
        The validated configuration.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, is not a mapping, or fails
            validation.

    Example:
        >>> cfg = load_config("examples/eval-demo.yaml")  # doctest: +SKIP
        >>> cfg.metrics.k  # doctest: +SKIP
        3
    """
    file = Path(path)
    if not file.is_file():
        raise ConfigError(f"Config file '{path}' not found. Check the --config argument.")
    try:
        raw: Any = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file '{path}' is not valid YAML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot read config file '{path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file '{path}' must contain a YAML mapping at the top level.")
    try:
        return EvalConfig.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(f"Invalid config '{path}': {details}") from exc

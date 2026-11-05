# Contributing

Thanks for helping. EvalKit-Lite aims to stay small, so please open an issue before adding a
large feature.

## Development setup

You need Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/your-username/evalkit-lite.git
cd evalkit-lite
uv sync --extra dev
```

## Running checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pydocstyle --convention=google src/evalkit
uv run mypy
uv run pytest                      # includes the 80% coverage gate
uv run mkdocs build --strict       # documentation
```

Tests never touch the network: HTTP is mocked with `respx`, and judges are replaced by
`MockJudge`.

## Adding a metric

1. Write a pure function in `src/evalkit/metrics/` with a Google-style docstring and an `Example`.
2. Export it from `src/evalkit/metrics/__init__.py`.
3. Compute it in `evalkit.runner.run` and add the key to `_summarize`.
4. Add a label in `report.metric_label` and, if lower is better, handle it in `report.verdict`.
5. Add tests in `tests/test_metrics.py` and document it in `docs/explanation/metrics.md`.

## Adding an adapter

1. Create `src/evalkit/adapters/<name>.py` with a class implementing `retrieve(query, k) -> list[str]`. Import heavy libraries inside `__init__` so the CLI stays fast.
2. Raise `RetrievalError` with an actionable message for any failure.
3. Add the adapter name to the `Literal` in `RetrieverConfig` and dispatch it in `adapters/factory.py`.
4. Export it from `adapters/__init__.py`, add tests and document the config fields.

## Adding a judge

1. Create `src/evalkit/judges/<name>.py` with an async `judge(prompt) -> str`.
2. Translate HTTP failures: 429 to `RateLimitError`, 5xx to `ServerError`, everything permanent to `JudgeError`.
3. Add the provider to `JudgeConfig.provider` and `build_judge`.
4. Test it with `respx`. No test may need the network.

## Pull request checklist

- [ ] `ruff check`, `ruff format --check`, `pydocstyle`, `mypy` and `pytest` pass locally.
- [ ] New code has type hints and Google-style docstrings.
- [ ] New behavior has tests; coverage stays at or above 80%.
- [ ] Error messages say what is wrong and how to fix it.
- [ ] No silent failures: every `except` re-raises, logs at WARNING or above, or returns a documented sentinel.
- [ ] Docs and `docs/changelog.md` are updated.
- [ ] `uv run mkdocs build --strict` passes.

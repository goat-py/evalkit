# EvalKit-Lite

> Local-first CLI for reproducible RAG evaluation. Not a platform. Not a dashboard. 500 lines that answer: **did it get better or worse?**

[![CI](https://github.com/your-username/evalkit-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/evalkit-lite/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/evalkit-lite)](https://pypi.org/project/evalkit-lite/)
[![Python versions](https://img.shields.io/pypi/pyversions/evalkit-lite)](https://pypi.org/project/evalkit-lite/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-blue)](https://your-username.github.io/evalkit-lite/)

You describe a **baseline** and a **candidate** RAG retriever in YAML, run one command, and get a
table with three answers: retrieval hit rate, faithfulness (LLM-as-judge), and latency. No cloud
account, no dashboard, no subscription. Runs on a free OpenRouter model or a local Ollama model.

## Why not LangSmith?

| | EvalKit-Lite | Hosted evaluation platforms |
|---|---|---|
| Setup time | About 15 minutes | Account, project, SDK wiring |
| Where data lives | Your machine | Vendor cloud |
| Cost | Free (OpenRouter free tier or Ollama) | Free tier, then subscription |
| Interface | One CLI command and a table | Web dashboard |
| Reproducibility | One YAML file in git | Settings spread across a UI |
| Scope | Compare two versions | Tracing, datasets, monitoring, teams |

## Features

- Compare two retriever versions from one YAML file.
- Three metrics: hit rate@k (plus MRR), faithfulness via LLM judge, latency p50/p95.
- Adapters for Chroma, FAISS, and any Python callable (`module:function`).
- Judges: OpenRouter (free default model) and local Ollama.
- Built-in rate limiting (RPM and RPD) and retries that honor `Retry-After`.
- Terminal, HTML, and JSON reports, each listing the three worst cases per metric.
- Clear exit codes (0-4) so scripts can react to failures.

## Prerequisites

- Python 3.10 or newer.
- One judge backend: an [OpenRouter](https://openrouter.ai) API key (free tier works) **or**
  [Ollama](https://ollama.com) running locally with `llama3.2` pulled.
- Git, to clone the repository (the demo files live in `examples/`).

## Install

```bash
git clone https://github.com/your-username/evalkit-lite.git
cd evalkit-lite
python -m venv .venv && source .venv/bin/activate
pip install .
```

Or install only the CLI from PyPI (you then bring your own config and data):

```bash
pip install evalkit-lite
```

## Quickstart

```bash
export OPENROUTER_API_KEY="sk-or-..."          # 1. free key from openrouter.ai
python examples/rag_demo.py                    # 2. build two Chroma indices (downloads a small model)
evalkit run --config examples/eval-demo.yaml   # 3. compare them
```

No API key? Use Ollama instead: `ollama pull llama3.2`, then run
`evalkit run --config examples/eval-demo-ollama.yaml`.

Example output from a real run (latency and judge scores will differ on your machine):

```text
                   chunk-256 vs chunk-512
┏━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┓
┃ Metric       ┃ Baseline ┃ Candidate ┃    Delta ┃ Verdict ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━┩
│ Hit rate@3   │    0.917 │     0.917 │   +0.000 │ same    │
│ MRR@3        │    0.778 │     0.764 │   -0.014 │ worse   │
│ Faithfulness │    0.875 │     0.875 │   +0.000 │ same    │
│ Latency p50  │   7.1 ms │    7.3 ms │  +0.1 ms │ same    │
│ Latency p95  │  30.3 ms │   15.2 ms │ -15.1 ms │ better  │
└──────────────┴──────────┴───────────┴──────────┴─────────┘
Candidate is better on 1 of 5 metrics, worse on 1.
```

Use `--output html --html-path report.html` for a shareable page or `--output json` for scripts.

## Configuration

Behavior is configured in YAML (see [`examples/eval-demo.yaml`](examples/eval-demo.yaml)).
These environment variables are read at runtime:

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | none | API key for the OpenRouter judge (name configurable via `judge.api_key_env`) |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama base URL when `judge.base_url` is not set |
| `EVALKIT_LOG_LEVEL` | `INFO` | Log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

## Documentation

Full documentation, including the config reference, CLI reference, and explanations of the metrics:
<https://your-username.github.io/evalkit-lite/>

## Contributing

Contributions are welcome. Set up the dev environment with `uv sync --extra dev`, run
`uv run pytest`, and read the [contributing guide](docs/contributing.md) before opening a pull
request.

## License

[MIT](LICENSE) © 2026 Your Name

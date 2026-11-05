# EvalKit-Lite

**Local-first CLI for reproducible RAG evaluation.** Not a platform. Not a dashboard.
About 500 lines that answer one question: *did it get better or worse?*

[Get started in 15 minutes](getting-started/quickstart.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/your-username/evalkit-lite){ .md-button }

You describe a **baseline** and a **candidate** retriever in YAML, run one command, and read a
table with retrieval hit rate, faithfulness (LLM-as-judge) and latency. It runs on a free
OpenRouter model or a local Ollama model. There is no cloud account, no dashboard and no
subscription.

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

- Compare two retriever versions defined in one YAML file.
- Hit rate@k, MRR@k, faithfulness (LLM judge) and latency p50/p95.
- Adapters for Chroma, FAISS and any Python callable (`module:function`).
- OpenRouter and Ollama judges with RPM/RPD limits and `Retry-After`-aware retries.
- Terminal, HTML and JSON reports that list the three worst cases per metric.
- Distinct exit codes (0-4) for scripts and CI.

## Quickstart

```bash
export OPENROUTER_API_KEY="sk-or-..."          # free key from openrouter.ai
python examples/rag_demo.py                    # build two Chroma indices
evalkit run --config examples/eval-demo.yaml   # compare them
```

No API key? Use [Ollama](how-to/ollama.md) with `examples/eval-demo-ollama.yaml`.

## Read more

Start with the [installation guide](getting-started/installation.md), then the
[quickstart tutorial](getting-started/quickstart.md). The [configuration reference](reference/config.md)
and [CLI reference](reference/cli.md) describe every option, and
[Metrics](explanation/metrics.md) explains what the numbers mean and where they mislead.

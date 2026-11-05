# Why EvalKit-Lite

## The problem

You are building a RAG system and keep changing it: a different chunk size, a new retriever,
another prompt. Each change feels like an improvement, but you only have a handful of manual
queries to judge it. Without a repeatable comparison you cannot tell whether version 2 is
actually better or just different. Full evaluation platforms solve this, but they ask for an
account, an SDK integration and a dashboard before you see a single number.

## Design principles

1. **One question.** The tool answers "did it get better or worse?" and nothing else.
2. **Local first.** Data, configs and results stay on your machine. The only network traffic is the judge call you choose (OpenRouter or local Ollama) and the one-time embedding model download.
3. **Configuration is a file.** A comparison is one YAML file you can commit, review and rerun.
4. **Small enough to read.** The core is roughly 500 lines of readable Python. If a metric surprises you, read the code.
5. **Fail loudly.** Unknown config keys, missing files and empty datasets stop the run with an actionable message. Partial failures are listed, never hidden.
6. **Cheap to try.** A free OpenRouter model or a local Ollama model is enough.

## Comparison

| | EvalKit-Lite | LangSmith | DeepEval | Opik |
|---|---|---|---|---|
| Primary form | CLI and YAML | Hosted platform with SDK | Python testing framework | Platform with SDK, self-hostable |
| Needs an account | No | Yes | No for the library | Optional (self-host or cloud) |
| Dashboard | No (HTML report) | Yes | Optional cloud | Yes |
| Metric breadth | Hit rate, MRR, faithfulness, latency | Broad, plus tracing | Very broad | Broad, plus tracing |
| Compares two versions in one command | Yes, its only job | Via experiments | Via test runs | Via experiments |
| Best for | Quick, reproducible A/B of retrievers | Teams tracing and monitoring production | Rich LLM unit tests in CI | Observability and evaluation together |

This table is a general orientation based on how each project positions itself; check their
documentation for current details.

## When not to use EvalKit-Lite

- You need production tracing, monitoring or team dashboards.
- You need many metrics (answer relevancy, context precision, toxicity, and so on).
- You evaluate generation quality of a full pipeline rather than comparing retrievers.
- You need human annotation workflows.
- Your dataset has thousands of questions and you need parallel infrastructure.

EvalKit-Lite is a starting point. When you outgrow it, keep your JSONL dataset and move it to a
larger tool.

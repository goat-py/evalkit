# Quickstart

This tutorial follows one path: compare two Chroma indices of a small FastAPI documentation
corpus, built with chunk sizes 256 and 512, using a free OpenRouter judge. It takes about 15
minutes. If you prefer a local judge, follow [Use Ollama](../how-to/ollama.md) instead of step 2.

## 1. Install

```bash
git clone https://github.com/your-username/evalkit-lite.git
cd evalkit-lite
python -m venv .venv && source .venv/bin/activate
pip install .
```

## 2. Set your API key

Create a free key at [openrouter.ai/keys](https://openrouter.ai/keys), then:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

## 3. Build the two indices

```bash
python examples/rag_demo.py
```

The script reads `examples/corpus.jsonl` (30 short documents), splits them into chunks of at
most 256 and 512 characters, embeds them with fastembed and writes `./chroma_db` and
`./chroma_db_v2`. The first run downloads a small embedding model.

## 4. Run the comparison

```bash
evalkit run --config examples/eval-demo.yaml
```

The 12 questions in `examples/qa-demo.jsonl` are sent to both retrievers. Faithfulness makes
24 judge calls (two per question), which fits the free-tier daily budget.

## 5. Read the result

Your latency and judge scores will differ, but the output looks like this. In this demo the
candidate (whole documents) is not better than the baseline (half-sized chunks), which is a
valid result: the tool reports "worse" or "same" as readily as "better".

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

Below the table the tool prints the three worst questions for each metric, so you can see
*where* the candidate lost. Add `--output html --html-path report.html` for a shareable page or
`--output json` for scripts.

## Next steps

- [Configuration reference](../reference/config.md): point the config at your own indices and questions.
- [Metrics](../explanation/metrics.md): what hit rate, MRR and faithfulness do and do not tell you.
- [CLI reference](../reference/cli.md): exit codes for CI.
- [Use OpenRouter](../how-to/openrouter.md): limits and troubleshooting.

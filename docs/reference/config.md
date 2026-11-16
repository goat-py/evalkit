# Configuration reference

A config is one YAML file. **Unknown keys are rejected**, so a typo such as `max_rmp` fails with
a clear message instead of being ignored. Relative paths are resolved against the directory you
run `evalkit` from.

## Full example

```yaml
name: "FastAPI docs: chunk-256 vs chunk-512"

dataset:
  path: examples/qa-demo.jsonl
  corpus_path: examples/corpus.jsonl
  limit: 12

baseline:
  name: chunk-256
  adapter: chroma
  path: ./chroma_db
  collection: docs
  embedding_model: BAAI/bge-small-en-v1.5

candidate:
  name: chunk-512
  adapter: chroma
  path: ./chroma_db_v2
  collection: docs
  embedding_model: BAAI/bge-small-en-v1.5

judge:
  provider: openrouter
  model: nvidia/nemotron-3-ultra-550b-a55b:free
  api_key_env: OPENROUTER_API_KEY
  max_rpm: 10
  max_rpd: 50
  max_attempts: 4
  backoff_base: 2.0
  timeout: 60.0

metrics:
  k: 3
  faithfulness: true
  verdict_tolerance: 0.01
```

## Top level

| Field | Type | Default | Constraint | Description |
|---|---|---|---|---|
| `name` | string | `evalkit run` | none | Title shown in reports. |
| `dataset` | object | required | none | Questions and corpus. |
| `baseline` | object | required | none | The reference retriever. |
| `candidate` | object | required | none | The retriever under test. |
| `judge` | object | defaults below | none | Faithfulness judge. |
| `metrics` | object | defaults below | none | Metric settings. |

## `dataset`

| Field | Type | Default | Constraint | Description |
|---|---|---|---|---|
| `path` | string | required | file must exist | JSONL of `{"query", "relevant_ids", "answer"}`. |
| `corpus_path` | string or null | `null` | required when `metrics.faithfulness` is true; file must exist | JSONL of `{"id", "text"}` used to build the judge's context. |
| `limit` | integer or null | `null` | `>= 1` | Use only the first N questions. |

## `baseline` and `candidate`

| Field | Type | Default | Constraint | Description |
|---|---|---|---|---|
| `name` | string | required | none | Label shown in reports. |
| `adapter` | string | required | `chroma`, `faiss` or `callable` | Retriever type. |
| `path` | string or null | `null` | required for `chroma` and `faiss` | Chroma persist directory, or FAISS directory with `index.faiss` and `id_map.json`. |
| `collection` | string | `docs` | none | Chroma collection name (`chroma` only). |
| `target` | string or null | `null` | required for `callable`; form `module:function` | Function `(query: str, k: int) -> list[str]`. |
| `embedding_model` | string | `BAAI/bge-small-en-v1.5` | fastembed model name | Embeds queries (`chroma` and `faiss`). Must match the indexing model. |

## `judge`

| Field | Type | Default | Constraint | Description |
|---|---|---|---|---|
| `provider` | string | `openrouter` | `openrouter`, `ollama` or `mock` | Judge backend. `mock` returns a fixed score and is meant for tests. |
| `model` | string or null | provider default | none | `nvidia/nemotron-3-ultra-550b-a55b:free` for OpenRouter, `llama3.2` for Ollama. |
| `api_key_env` | string | `OPENROUTER_API_KEY` | none | Environment variable holding the OpenRouter key. |
| `base_url` | string or null | `null` | none | Override the API base URL. Ollama also reads `OLLAMA_HOST`. |
| `max_rpm` | integer | `10` | `>= 0` | Requests per minute and maximum concurrency. `0` disables the limit (concurrency falls back to 8). |
| `max_rpd` | integer | `50` | `>= 0` | Requests per day. `0` disables the cap. |
| `max_attempts` | integer | `4` | `>= 1` | Attempts per judge call. |
| `backoff_base` | number | `2.0` | `> 0` | Exponential backoff base in seconds. |
| `timeout` | number | `60.0` | `> 0` | HTTP timeout per request in seconds. |

## `metrics`

| Field | Type | Default | Constraint | Description |
|---|---|---|---|---|
| `k` | integer | `3` | `>= 1` | Cut-off for hit rate@k, MRR@k and the number of documents given to the judge. |
| `faithfulness` | boolean | `true` | none | Run the LLM judge. `false` skips it and needs no corpus or key. |
| `verdict_tolerance` | number | `0.01` | `>= 0` | Absolute delta below which hit rate, MRR and faithfulness are "same". Latency uses `max(1 ms, 5% of baseline)`. |

## Validation rules

- Unknown keys anywhere raise a `ConfigError` naming the key.
- `dataset.path` must exist, otherwise: `Dataset file '...' not found. Check dataset.path in your config.`
- With `metrics.faithfulness: true`, `dataset.corpus_path` must be set and exist.
- `chroma` and `faiss` retrievers need `path`; `callable` retrievers need `target`.
- `judge.max_rpm` above 20 with `provider: openrouter` emits a warning (the free tier allows about 20).
- Every `relevant_ids` entry should exist in the corpus. EvalKit-Lite does not cross-check this at run time; the repository test suite does so for the bundled demo data.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | none | OpenRouter key (name set by `judge.api_key_env`). |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama base URL when `judge.base_url` is unset. |
| `EVALKIT_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |

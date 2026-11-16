# Use OpenRouter

[OpenRouter](https://openrouter.ai) gives one API key access to many models, including free
ones. EvalKit-Lite uses `nvidia/nemotron-3-ultra-550b-a55b:free` as its default judge. Free model
names on OpenRouter change over time (the previous default was retired and returned HTTP 404), so
check [openrouter.ai/models](https://openrouter.ai/models) before your first run and update
`judge.model` if the slug is gone.

## Get a key

1. Create an account at [openrouter.ai](https://openrouter.ai).
2. Open [openrouter.ai/keys](https://openrouter.ai/keys) and create a key.
3. Export it in the shell that runs EvalKit-Lite:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

Use `judge.api_key_env` if you keep the key in a differently named variable.

## Free tier limits

Free models are rate limited. The figures below were typical when this page was written;
OpenRouter changes them, so check [the current limits](https://openrouter.ai/docs/api-reference/limits).

| Limit | Typical free value | EvalKit-Lite setting | Default |
|---|---|---|---|
| Requests per minute | about 20 | `judge.max_rpm` | 10 |
| Requests per day | about 50 (more after buying credits) | `judge.max_rpd` | 50 |

A run makes two judge calls per question (baseline and candidate). The 12-question demo uses
24 calls. EvalKit-Lite refuses to exceed `max_rpd` and stops with exit code 2.

## Troubleshooting

**HTTP 429 (rate limit).** EvalKit-Lite retries automatically and honors the `Retry-After`
header. If it still fails you see `Retries exhausted` and exit code 3. Lower `judge.max_rpm`,
shorten the dataset with `dataset.limit`, or wait a few minutes. Free models are shared, so
429s can occur even under your own limit.

**HTTP 404 (model not found).** The model slug in `judge.model` is wrong or the free variant
was retired. Pick another model from [openrouter.ai/models](https://openrouter.ai/models) and
update `judge.model`. This is not retried.

**`Invalid API key (HTTP 401)`.** The key is wrong, revoked or not exported in this shell.
Print it with `echo $OPENROUTER_API_KEY` to check.

**`Environment variable OPENROUTER_API_KEY is not set`.** Export the key, or change
`judge.api_key_env`.

**`Daily limit of N judge requests reached`.** Exit code 2. Wait for the daily reset, raise
`judge.max_rpd` if your account allows it, or switch to Ollama.

## Fall back to Ollama

If OpenRouter is rate limiting you, run the same comparison on a local model:

```bash
evalkit run --config examples/eval-demo-ollama.yaml
```

See [Use Ollama](ollama.md).

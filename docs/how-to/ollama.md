# Use Ollama

[Ollama](https://ollama.com) runs open models on your own machine. It needs no API key and has
no rate limit, which makes it the easiest way to try EvalKit-Lite offline.

## Install Ollama

Follow the installer for your OS at [ollama.com/download](https://ollama.com/download). On
Linux the one-liner from that page works. Then check that the server answers:

```bash
curl http://localhost:11434/api/version
```

If the command fails, start the server with `ollama serve`.

## Pull the model

```bash
ollama pull llama3.2
```

The model is about 2 GB. Any chat model works; set `judge.model` to its name. Larger models
judge better but are slower.

## Configure EvalKit-Lite

`examples/eval-demo-ollama.yaml` already contains this block:

```yaml
judge:
  provider: ollama
  model: llama3.2
  max_rpm: 0        # no rate limit; up to 8 judge calls run at once
  max_rpd: 0        # no daily cap
  timeout: 180.0    # first request may load the model into memory
```

By default EvalKit-Lite talks to `http://localhost:11434/api/chat`. Change the address with
`judge.base_url` or the `OLLAMA_HOST` environment variable.

```bash
python examples/rag_demo.py
evalkit run --config examples/eval-demo-ollama.yaml
```

## Troubleshooting

**`Cannot reach Ollama at http://localhost:11434. Is Ollama running?`** : start the server
(`ollama serve`) or fix `judge.base_url`. Inside Docker, `localhost` is the container itself;
use the service name, for example `OLLAMA_HOST=http://ollama:11434`.

**`Ollama has no model 'llama3.2'`** : run `ollama pull llama3.2`.

**`Ollama request timed out`** : the model may still be loading. Retry, or raise
`judge.timeout`.

**Scores look noisy.** Small local models are unreliable judges. Try a larger model, and read
the limitations in [Metrics](../explanation/metrics.md).

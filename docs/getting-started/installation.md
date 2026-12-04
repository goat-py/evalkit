# Installation

EvalKit-Lite needs **Python 3.10 or newer**. The demo also needs either an
[OpenRouter](../how-to/openrouter.md) API key or [Ollama](../how-to/ollama.md).

## pip

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install evalkit-lite
evalkit --version
```

The PyPI package contains the CLI only. To run the demo you also need the `examples/` folder,
so clone the repository instead (see "From source").

## uv

```bash
uv venv
uv pip install evalkit-lite
uv run evalkit --version
```

## From source

```bash
git clone https://github.com/your-username/evalkit-lite.git
cd evalkit-lite
python -m venv .venv && source .venv/bin/activate
pip install .
```

For development use `uv sync --extra dev` (see [Contributing](../contributing.md)).

## Docker

The compose file starts Ollama, pulls `llama3.2`, builds the demo indices and runs the
comparison. No API key is needed.

```bash
docker compose up --build
```

The first run downloads the Ollama model (about 2 GB) and the embedding model, so it takes a
while. Later runs reuse the cached volumes.

## Troubleshooting

**`evalkit: command not found`** : activate the virtual environment you installed into, or run
`python -m evalkit.cli`.

**Installation is slow or large** : `chromadb`, `faiss-cpu` and `fastembed` are sizeable
packages. A first install can take several minutes.

**`ModuleNotFoundError: No module named 'evalkit'` when running `examples/rag_demo.py`** : the
script imports the package. Install it (`pip install .`) into the environment you run the
script with.

**fastembed cannot download its model** : the embedding model is fetched from the internet on
first use. Check your connection or proxy settings, then run `python examples/rag_demo.py`
again.

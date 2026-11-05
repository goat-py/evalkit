"""Build two Chroma indices of the demo corpus with different chunk sizes.

Reads ``examples/corpus.jsonl`` and writes:

* ``./chroma_db``    - chunks of at most 256 characters (the "baseline")
* ``./chroma_db_v2`` - chunks of at most 512 characters (the "candidate")

Embeddings come from fastembed (model ``BAAI/bge-small-en-v1.5``, about 130 MB). The only
network access is the one-time model download performed by fastembed on first use; after that
the script runs offline.

Usage:
    python examples/rag_demo.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import chromadb

from evalkit.adapters.chroma import DEFAULT_EMBEDDING_MODEL, FastEmbedFunction

CORPUS_PATH = Path("examples/corpus.jsonl")
VARIANTS = {"./chroma_db": 256, "./chroma_db_v2": 512}
COLLECTION = "docs"


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split ``text`` into word-aligned chunks of at most ``chunk_size`` characters.

    Args:
        text: The document text.
        chunk_size: Maximum characters per chunk.

    Returns:
        The chunks in order. A single word longer than ``chunk_size`` becomes its own chunk.
    """
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for word in text.split():
        extra = len(word) + (1 if current else 0)
        if current and length + extra > chunk_size:
            chunks.append(" ".join(current))
            current, length = [word], len(word)
        else:
            current.append(word)
            length += extra
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_corpus(path: Path) -> list[dict[str, str]]:
    """Read the corpus JSONL file.

    Args:
        path: Path to ``corpus.jsonl``.

    Returns:
        A list of ``{"id", "text"}`` dicts.
    """
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_index(
    corpus: list[dict[str, str]], target: str, chunk_size: int, embed: FastEmbedFunction
) -> int:
    """Create one persistent Chroma index.

    Args:
        corpus: Documents to index.
        target: Directory of the persistent client. Existing contents are replaced.
        chunk_size: Maximum characters per chunk.
        embed: The embedding function.

    Returns:
        The number of chunks stored.
    """
    shutil.rmtree(target, ignore_errors=True)
    client = chromadb.PersistentClient(path=target)
    collection = client.create_collection(name=COLLECTION, embedding_function=embed)
    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    for doc in corpus:
        for number, chunk in enumerate(chunk_text(doc["text"], chunk_size)):
            ids.append(f"{doc['id']}#{number}")
            texts.append(chunk)
            metadatas.append({"doc_id": doc["id"], "chunk": number})
    collection.add(ids=ids, documents=texts, metadatas=metadatas)  # type: ignore[arg-type]
    return len(ids)


def main() -> int:
    """Build both indices.

    Returns:
        Process exit code: 0 on success, 1 if the corpus file is missing.
    """
    if not CORPUS_PATH.is_file():
        print(f"{CORPUS_PATH} not found. Run this script from the repository root.")
        return 1
    corpus = load_corpus(CORPUS_PATH)
    embed = FastEmbedFunction(DEFAULT_EMBEDDING_MODEL)
    for target, chunk_size in VARIANTS.items():
        count = build_index(corpus, target, chunk_size, embed)
        print(f"Built {target}: {count} chunks (chunk_size={chunk_size}) from {len(corpus)} docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""FAISS adapter."""

from __future__ import annotations

import json
from pathlib import Path

from evalkit.adapters.chroma import DEFAULT_EMBEDDING_MODEL
from evalkit.exceptions import RetrievalError


class FAISSRetriever:
    """Retrieve ids from an on-disk FAISS index.

    Expected directory layout::

        <path>/
            index.faiss     # faiss.write_index(...) output; row i is the vector of document i
            id_map.json     # JSON list of strings; id_map[i] is the id of row i

    Queries are embedded with fastembed, so the index must have been built with the same model
    (and with the same normalization, if any).

    Args:
        path: Directory containing ``index.faiss`` and ``id_map.json``.
        embedding_model: fastembed model used to embed queries.

    Raises:
        RetrievalError: If a file is missing or unreadable, or the id map does not match the
            index size.
    """

    def __init__(self, path: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        """Load the index, the id map and the embedding model."""
        import faiss
        from fastembed import TextEmbedding

        directory = Path(path)
        index_file = directory / "index.faiss"
        id_map_file = directory / "id_map.json"
        for file in (index_file, id_map_file):
            if not file.is_file():
                raise RetrievalError(
                    f"FAISS file '{file}' not found. Expected '{path}/index.faiss' and "
                    f"'{path}/id_map.json'. Check retriever.path in your config."
                )
        try:
            self._index = faiss.read_index(str(index_file))
            id_map = json.loads(id_map_file.read_text(encoding="utf-8"))
        except (RuntimeError, ValueError, OSError) as exc:
            raise RetrievalError(f"Cannot load FAISS index from '{path}': {exc}") from exc
        if not isinstance(id_map, list) or len(id_map) != self._index.ntotal:
            raise RetrievalError(
                f"id_map.json in '{path}' must be a list with one id per index row "
                f"({self._index.ntotal} rows)."
            )
        self._ids = [str(i) for i in id_map]
        self._model = TextEmbedding(model_name=embedding_model)

    def retrieve(self, query: str, k: int) -> list[str]:
        """Return the ids of the ``k`` nearest documents.

        Args:
            query: The user question.
            k: Number of ids to return at most.

        Returns:
            Document ids, best first.

        Raises:
            RetrievalError: If embedding or searching fails.
        """
        import numpy as np

        try:
            vector = np.asarray(list(self._model.embed([query])), dtype="float32")
            _, positions = self._index.search(vector, k)
        except Exception as exc:
            raise RetrievalError(f"FAISS search failed for {query!r}: {exc}") from exc
        return [self._ids[p] for p in positions[0] if p >= 0]

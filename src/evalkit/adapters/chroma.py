"""Chroma adapter and the fastembed embedding function shared with the demo script."""

from __future__ import annotations

from typing import Any

from evalkit.exceptions import RetrievalError

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedFunction:
    """Chroma-compatible embedding function backed by fastembed.

    Use the same model when building and querying a collection, otherwise rankings are
    meaningless. ``examples/rag_demo.py`` and :class:`ChromaRetriever` both use this class.

    Args:
        model_name: A fastembed model name. The model is downloaded on first use.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        """Load the fastembed model."""
        from fastembed import TextEmbedding

        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - chroma API name
        """Embed a batch of texts.

        Args:
            input: Texts to embed.

        Returns:
            One embedding (list of floats) per text.
        """
        return [[float(x) for x in vec] for vec in self._model.embed(list(input))]

    def embed_query(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - chroma API name
        """Embed query texts (newer Chroma versions call this when searching).

        Args:
            input: Query texts to embed.

        Returns:
            One embedding per text, identical to :meth:`__call__`.
        """
        return self(input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        """Embed document texts (newer Chroma versions call this when indexing).

        Args:
            input: Document texts to embed.

        Returns:
            One embedding per text, identical to :meth:`__call__`.
        """
        return self(input)

    @staticmethod
    def name() -> str:
        """Return the identifier Chroma stores with the collection."""
        return "evalkit-fastembed"

    def get_config(self) -> dict[str, Any]:
        """Return a serializable config for Chroma's persistence layer."""
        return {"model_name": self._model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> FastEmbedFunction:
        """Rebuild the function from :meth:`get_config` output.

        Args:
            config: The stored config.

        Returns:
            A new embedding function.
        """
        return FastEmbedFunction(model_name=str(config.get("model_name", DEFAULT_EMBEDDING_MODEL)))


class ChromaRetriever:
    """Retrieve ids from a persistent Chroma collection.

    Args:
        path: Directory passed to ``chromadb.PersistentClient``.
        collection: Collection name.
        embedding_model: fastembed model used to embed queries. Must match the model used to
            build the collection.

    Raises:
        RetrievalError: If the collection cannot be opened.
    """

    def __init__(
        self,
        path: str,
        collection: str = "docs",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        """Open the collection."""
        import chromadb

        try:
            client = chromadb.PersistentClient(path=path)
            embedding_function: Any = FastEmbedFunction(embedding_model)
            self._collection = client.get_collection(
                name=collection, embedding_function=embedding_function
            )
        except Exception as exc:  # chromadb raises several unrelated types
            raise RetrievalError(
                f"Cannot open Chroma collection '{collection}' at '{path}': {exc}. "
                "Did you run `python examples/rag_demo.py` first? Check retriever.path and "
                "retriever.collection."
            ) from exc

    def retrieve(self, query: str, k: int) -> list[str]:
        """Return the ids of the ``k`` nearest documents.

        Args:
            query: The user question.
            k: Number of ids to return at most.

        Returns:
            Document ids, best first. If a chunk stores a ``doc_id`` metadata field (as the demo
            script does), that value is returned instead of the chunk id, and duplicates are
            dropped, so several chunks of one document count once.

        Raises:
            RetrievalError: If the Chroma query fails.
        """
        try:
            result = self._collection.query(query_texts=[query], n_results=k, include=["metadatas"])
            chunk_ids = result["ids"][0]
            metadatas = (result.get("metadatas") or [[]])[0]
        except Exception as exc:
            raise RetrievalError(f"Chroma query failed for {query!r}: {exc}") from exc
        doc_ids: list[str] = []
        for position, chunk_id in enumerate(chunk_ids):
            metadata = metadatas[position] if position < len(metadatas) else None
            doc_id = str((metadata or {}).get("doc_id", chunk_id))
            if doc_id not in doc_ids:
                doc_ids.append(doc_id)
        return doc_ids

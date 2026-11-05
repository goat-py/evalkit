"""Build retrievers from configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from evalkit.adapters.base import Retriever
from evalkit.exceptions import ConfigError

if TYPE_CHECKING:
    from evalkit.config import RetrieverConfig


def build_retriever(config: RetrieverConfig) -> Retriever:
    """Create the retriever described by ``config``.

    Heavy dependencies (chromadb, faiss, fastembed) are imported only for the adapter in use.

    Args:
        config: Retriever settings from the YAML file.

    Returns:
        A ready-to-use retriever.

    Raises:
        ConfigError: If the adapter is unknown or a required field is missing.
        RetrievalError: If the retriever cannot be opened.
    """
    if config.adapter == "chroma":
        from evalkit.adapters.chroma import ChromaRetriever

        if not config.path:
            raise ConfigError(f"Retriever '{config.name}' needs 'path' for adapter 'chroma'.")
        return ChromaRetriever(
            path=config.path,
            collection=config.collection,
            embedding_model=config.embedding_model,
        )
    if config.adapter == "faiss":
        from evalkit.adapters.faiss import FAISSRetriever

        if not config.path:
            raise ConfigError(f"Retriever '{config.name}' needs 'path' for adapter 'faiss'.")
        return FAISSRetriever(path=config.path, embedding_model=config.embedding_model)
    if config.adapter == "callable":
        from evalkit.adapters.callable import CallableRetriever

        if not config.target:
            raise ConfigError(
                f"Retriever '{config.name}' needs 'target' ('module:function') for adapter "
                "'callable'."
            )
        return CallableRetriever(config.target)
    raise ConfigError(
        f"Unknown retriever adapter '{config.adapter}'. Use chroma, faiss or callable."
    )

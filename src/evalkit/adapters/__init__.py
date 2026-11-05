"""Retriever adapters."""

from __future__ import annotations

from evalkit.adapters.base import Retriever
from evalkit.adapters.callable import CallableRetriever
from evalkit.adapters.chroma import ChromaRetriever
from evalkit.adapters.factory import build_retriever
from evalkit.adapters.faiss import FAISSRetriever

__all__ = [
    "CallableRetriever",
    "ChromaRetriever",
    "FAISSRetriever",
    "Retriever",
    "build_retriever",
]

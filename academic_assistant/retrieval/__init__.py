"""Retrieval system for the Academic Research Assistant.

Provides text chunking and vector-based semantic search.
"""

from academic_assistant.retrieval.chunking import TextChunker
from academic_assistant.retrieval.vector_store import VectorStore

__all__ = ["TextChunker", "VectorStore"]

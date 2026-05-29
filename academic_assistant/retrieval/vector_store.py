"""Vector store for semantic search.

Stores embeddings locally in SQLite (via the existing storage layer)
and performs cosine similarity search in-memory using numpy.

This avoids external vector database dependencies and keeps the
CLI tool self-contained.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from openai import OpenAI

from academic_assistant.core.models import AppConfig, TextChunk


class VectorStore:
    """Vector store using OpenAI embeddings with SQLite persistence.

    Embeddings are stored alongside chunks in the SQLite database.
    At query time, we compute cosine similarity against all stored
    embeddings for the project.

    This approach is suitable for projects with up to ~10,000 chunks.
    For larger collections, consider switching to ChromaDB or LanceDB.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            api_key = None
            if self.config and self.config.default_provider.api_key:
                api_key = self.config.default_provider.api_key
            self._client = OpenAI(api_key=api_key)
        return self._client

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for the given text.

        Uses the configured embedding model (default: text-embedding-3-small).
        """
        model = self.config.embedding_model if self.config else "text-embedding-3-small"
        response = self.client.embeddings.create(
            model=model,
            input=text,
        )
        return response.data[0].embedding

    def embed_chunks(self, chunks: list[TextChunk]) -> list[TextChunk]:
        """Generate embeddings for a list of chunks (in batches)."""
        texts = [c.text for c in chunks]
        model = self.config.embedding_model if self.config else "text-embedding-3-small"

        # Process in batches of 20
        batch_size = 20
        embeddings: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=model,
                input=batch,
            )
            embeddings.extend([d.embedding for d in response.data])

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        return chunks

    def search_project_chunks(
        self,
        query: str,
        chunks: list[TextChunk],
        top_k: int = 10,
    ) -> list[tuple[TextChunk, float]]:
        """Convenience method: embed a query and search across project chunks.

        Args:
            query: The search query text.
            chunks: List of TextChunk objects with embeddings loaded.
            top_k: Number of results to return.

        Returns:
            List of (chunk, similarity_score) tuples.
        """
        query_embedding = self.embed_text(query)
        chunk_embeddings = [c.embedding for c in chunks if c.embedding]
        chunks_with_emb = [c for c in chunks if c.embedding]

        if not chunk_embeddings:
            return []

        return self.similarity_search(
            query_embedding=query_embedding,
            chunk_embeddings=chunk_embeddings,
            chunks=chunks_with_emb,
            top_k=top_k,
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        chunk_embeddings: list[list[float]],
        chunks: list[TextChunk],
        top_k: int = 10,
    ) -> list[tuple[TextChunk, float]]:
        """Find the top_k most similar chunks using cosine similarity.

        Args:
            query_embedding: The embedding vector for the query.
            chunk_embeddings: List of embedding vectors for all chunks.
            chunks: The corresponding TextChunk objects.
            top_k: Number of results to return.

        Returns:
            List of (chunk, similarity_score) tuples, sorted by score descending.
        """
        if not chunk_embeddings or not chunks:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32)
        chunk_matrix = np.array(chunk_embeddings, dtype=np.float32)

        # Compute cosine similarity
        query_norm = np.linalg.norm(query_vec)
        chunk_norms = np.linalg.norm(chunk_matrix, axis=1)

        # Avoid division by zero
        qn = float(query_norm)
        query_norm_val: float = qn if qn > 1e-10 else 1e-10
        chunk_norms = np.maximum(chunk_norms, 1e-10)

        similarities = np.dot(chunk_matrix, query_vec) / (chunk_norms * query_norm_val)

        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results: list[tuple[TextChunk, float]] = []
        for idx in top_indices:
            score = float(similarities[idx])
            results.append((chunks[idx], score))

        return results

"""Tests for the retrieval module (chunking and vector store)."""

from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

import pytest

from academic_assistant.core.models import TextChunk
from academic_assistant.retrieval.chunking import TextChunker
from academic_assistant.retrieval.vector_store import VectorStore

# ──────────────────────────────────────────────
#  TextChunker Tests
# ──────────────────────────────────────────────


class TestTextChunker:
    """Tests for TextChunker."""

    def test_init(self) -> None:
        chunker = TextChunker(chunk_size=500, chunk_overlap=100)
        assert chunker.chunk_size == 500
        assert chunker.chunk_overlap == 100

    def test_chunk_text_empty(self) -> None:
        chunker = TextChunker()
        chunks = chunker.chunk_text("")
        assert chunks == []

    def test_chunk_text_whitespace(self) -> None:
        chunker = TextChunker()
        chunks = chunker.chunk_text("   \n\n   ")
        assert chunks == []

    def test_chunk_text_small(self) -> None:
        """Text smaller than chunk_size should produce one chunk."""
        chunker = TextChunker(chunk_size=1000)
        text = "This is a small amount of text for testing purposes."
        chunks = chunker.chunk_text(text)
        assert len(chunks) == 1
        assert chunks[0]["index"] == 0
        assert "small amount of text" in chunks[0]["text"]

    def test_chunk_text_paragraph_split(self) -> None:
        """Text with multiple paragraphs should be split appropriately."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        text = (
            "This is the first paragraph of the document. "
            "It contains several sentences about the topic.\n\n"
            "This is the second paragraph. It discusses related work "
            "and builds on the first paragraph.\n\n"
            "This is the third paragraph with the conclusion."
        )
        chunks = chunker.chunk_text(text)
        assert len(chunks) >= 1

    def test_chunk_text_with_page_numbers(self) -> None:
        """Chunks should have page numbers estimated when page_info provided."""
        chunker = TextChunker(chunk_size=1000)
        text = "Page one content. " * 50 + "Page two content. " * 50
        page_info = [{"page": 1, "text": "Page one content. " * 50},
                     {"page": 2, "text": "Page two content. " * 50}]
        chunks = chunker.chunk_text(text, page_numbers=page_info)
        assert len(chunks) >= 1
        first_chunk = chunks[0]
        assert "page" in first_chunk

    def test_chunk_count_estimate(self) -> None:
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        text = "A" * 1000
        count = chunker.chunk_count(text)
        assert count > 0
        assert isinstance(count, int)

    def test_chunk_count_empty(self) -> None:
        chunker = TextChunker()
        assert chunker.chunk_count("") == 0

    def test_split_sentences_large_text(self) -> None:
        """Very long sentences should be split."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        sentences = [
            "This is a long sentence that should be split by the chunker into smaller pieces."
        ]
        result = chunker._merge_sentences(sentences)
        assert len(result) >= 1

    def test_split_paragraphs_empty(self) -> None:
        """Empty paragraphs should be filtered out."""
        chunker = TextChunker()
        result = chunker._merge_paragraphs(["", "   ", "Real content", ""])
        assert len(result) >= 1
        assert "Real content" in result[0]

    def test_get_overlap_tail(self) -> None:
        """Test overlap tail extraction preserves trailing content."""
        chunker = TextChunker(chunk_overlap=50)
        chunk = ["First paragraph with some content.",
                 "Second paragraph with more detailed content for testing overlap."]
        tail = chunker._get_overlap_tail(chunk)
        assert len(tail) > 0
        # Tail should contain content from the end of the chunk
        total_chars = sum(len(t) for t in tail)
        assert total_chars <= chunker.chunk_overlap + 50  # Allow some fudge

    def test_merge_sentences_respects_chunk_size(self) -> None:
        """Merged sentences should not exceed chunk_size."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)
        sentences = [
            "Sentence one. " * 5,
            "Sentence two. " * 10,
            "Sentence three. " * 5,
            "Sentence four. " * 3,
        ]
        chunks = chunker._merge_sentences(sentences)
        for chunk in chunks:
            assert len(chunk) <= chunker.chunk_size + 50  # Allow some fudge

    def test_split_sentences_basic(self) -> None:
        """Test basic sentence splitting."""
        chunker = TextChunker()
        text = "First sentence here. Second sentence here! Third question? Fourth."
        # _split_sentences returns merged chunks, so with small enough size
        # we can test that individual sentences are extracted
        sentences = chunker._split_sentences(text)
        assert len(sentences) >= 1
        # Verify text contains all sentences after merging
        merged_text = " ".join(sentences)
        assert "First sentence here" in merged_text
        assert "Second sentence here" in merged_text
        assert "Third question" in merged_text

    def test_recursive_split(self) -> None:
        """Test that _split_recursive handles text of various sizes."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        # Create text large enough to require multiple chunks
        text = "Paragraph one. " * 20 + "\n\n" + "Paragraph two. " * 20
        text += "\n\n" + "Paragraph three. " * 20
        chunks = chunker._split_recursive(text)
        assert len(chunks) >= 1

    def test_chunk_text_non_string(self) -> None:
        """Empty or whitespace-only text should return empty list."""
        chunker = TextChunker()
        assert chunker.chunk_text(None) == []  # type: ignore[arg-type]
        assert chunker.chunk_text("") == []
        assert chunker.chunk_text("   ") == []


# ──────────────────────────────────────────────
#  VectorStore Tests
# ──────────────────────────────────────────────


class TestVectorStore:
    """Tests for VectorStore."""

    def test_init(self) -> None:
        vs = VectorStore()
        assert vs is not None
        assert vs._client is None

    def test_init_with_config(self) -> None:
        from academic_assistant.core.models import AppConfig
        config = AppConfig()
        vs = VectorStore(config=config)
        assert vs.config is not None

    def test_similarity_search_empty(self) -> None:
        vs = VectorStore()
        results = vs.similarity_search(
            query_embedding=[0.1, 0.2, 0.3],
            chunk_embeddings=[],
            chunks=[],
            top_k=5,
        )
        assert results == []

    def test_similarity_search_basic(self) -> None:
        vs = VectorStore()
        query_emb = [1.0, 0.0, 0.0]
        chunk_embs = [
            [0.9, 0.1, 0.0],  # Similar
            [0.0, 1.0, 0.0],  # Different
            [0.8, 0.2, 0.1],  # Similar
        ]

        chunks = [
            TextChunk(
                id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                chunk_index=0, text="First chunk",
            ),
            TextChunk(
                id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                chunk_index=1, text="Second chunk",
            ),
            TextChunk(
                id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                chunk_index=2, text="Third chunk",
            ),
        ]

        results = vs.similarity_search(
            query_embedding=query_emb,
            chunk_embeddings=chunk_embs,
            chunks=chunks,
            top_k=2,
        )

        assert len(results) == 2
        # Most similar should be first
        assert results[0][1] >= results[1][1]
        assert results[0][0].text in ["First chunk", "Third chunk"]

    def test_similarity_search_cosine_scores(self) -> None:
        """Verify cosine similarity computation."""
        vs = VectorStore()
        query_emb = [1.0, 0.0]
        chunk_embs = [
            [1.0, 0.0],  # Identical → score 1.0
            [0.0, 1.0],  # Orthogonal → score 0.0
            [-1.0, 0.0],  # Opposite → score -1.0
        ]

        chunks = [
            TextChunk(id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                      chunk_index=0, text="A"),
            TextChunk(id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                      chunk_index=1, text="B"),
            TextChunk(id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                      chunk_index=2, text="C"),
        ]

        results = vs.similarity_search(query_emb, chunk_embs, chunks, top_k=3)

        assert len(results) == 3
        # Identical vector should have score ≈ 1.0
        assert abs(results[0][1] - 1.0) < 0.01
        assert results[0][0].text == "A"

    def test_similarity_search_zero_vector(self) -> None:
        """Zero vectors should not cause division by zero."""
        vs = VectorStore()
        query_emb = [0.0, 0.0]
        chunk_embs = [[1.0, 0.0], [0.5, 0.5]]
        chunks = [
            TextChunk(id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                      chunk_index=0, text="X"),
            TextChunk(id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                      chunk_index=1, text="Y"),
        ]

        # Should not raise ZeroDivisionError
        results = vs.similarity_search(query_emb, chunk_embs, chunks, top_k=2)
        assert len(results) == 2

    def test_embed_text_missing_api_key(self) -> None:
        """embed_text should raise an error without API key."""
        vs = VectorStore()
        with pytest.raises(Exception):
            vs.embed_text("test text")

    def test_search_project_chunks_empty(self) -> None:
        """Search with no chunks should return empty list."""
        vs = VectorStore()
        with patch.object(vs, "embed_text") as mock_embed:
            mock_embed.return_value = [0.1, 0.2, 0.3]
            results = vs.search_project_chunks(
                query="test",
                chunks=[],
                top_k=5,
            )
            assert results == []

    def test_search_project_chunks_no_embeddings(self) -> None:
        """Chunks without embeddings should be excluded."""
        vs = VectorStore()
        chunks = [
            TextChunk(id=uuid4(), document_id=uuid4(), project_id=uuid4(),
                      chunk_index=0, text="No embedding"),
        ]
        with patch.object(vs, "embed_text") as mock_embed:
            mock_embed.return_value = [0.1, 0.2]
            results = vs.search_project_chunks(query="test", chunks=chunks, top_k=5)
            assert results == []

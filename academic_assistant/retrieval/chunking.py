"""Text chunking for document retrieval.

Splits documents into manageable chunks for embedding and search.
Supports recursive splitting on paragraph and sentence boundaries.
"""

from __future__ import annotations

import re
from typing import Any, Optional


class TextChunker:
    """Split text into chunks for embedding and retrieval.

    Uses a recursive splitting strategy:
    1. Split on double newlines (paragraphs)
    2. If chunks are too large, split on single newlines
    3. If still too large, split on sentence boundaries
    4. As a last resort, split on character count
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(
        self, text: str,
        page_numbers: Optional[list[dict[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        """Split text into chunks with metadata.

        Args:
            text: The full text to chunk.
            page_numbers: Optional page mapping info.

        Returns:
            List of dicts with 'text', 'index', and optionally 'page'.
        """
        if not text or not text.strip():
            return []

        chunks: list[dict[str, Any]] = []
        current_chunks = self._split_recursive(text)

        for i, chunk_text in enumerate(current_chunks):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            chunk_entry: dict[str, Any] = {
                "text": chunk_text,
                "index": i,
            }

            # Estimate page number if page mapping is provided
            if page_numbers:
                # Simple heuristic: distribute pages proportionally
                char_position = sum(len(c["text"]) for c in chunks)
                total_chars = len(text)
                if total_chars > 0:
                    page_idx = int((char_position / total_chars) * len(page_numbers))
                    chunk_entry["page"] = min(page_idx + 1, len(page_numbers))

            chunks.append(chunk_entry)

        return chunks

    def _split_recursive(self, text: str) -> list[str]:
        """Recursively split text into chunks of at most chunk_size."""
        # Try paragraph splitting first
        paragraphs = re.split(r"\n\s*\n", text)
        return self._merge_paragraphs(paragraphs)

    def _merge_paragraphs(self, paragraphs: list[str]) -> list[str]:
        """Merge paragraphs into chunks of appropriate size."""
        chunks: list[str] = []
        current_chunk: list[str] = []

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If this single paragraph exceeds chunk_size, split it further
            if len(para) > self.chunk_size:
                # Flush current chunk first
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []

                # Split the large paragraph on sentences
                sub_chunks = self._split_sentences(para)
                chunks.extend(sub_chunks)
                continue

            # Check if adding this paragraph would exceed chunk_size
            candidate = "\n\n".join(current_chunk + [para])
            if len(candidate) > self.chunk_size and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                # Start new chunk with overlap
                current_chunk = self._get_overlap_tail(current_chunk)
                current_chunk.append(para)
            else:
                current_chunk.append(para)

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks or (["\n\n".join(paragraphs)] if paragraphs else [])

    def _split_sentences(self, text: str) -> list[str]:
        """Split a large text on sentence boundaries."""
        # Simple sentence splitting
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return self._merge_sentences(sentences)

    def _merge_sentences(self, sentences: list[str]) -> list[str]:
        """Merge sentences into chunks of appropriate size."""
        chunks: list[str] = []
        current: list[str] = []

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            if len(sent) > self.chunk_size:
                # Sentence is too long, split on character boundary
                if current:
                    chunks.append(" ".join(current))
                    current = []
                for i in range(0, len(sent), self.chunk_size):
                    chunks.append(sent[i:i + self.chunk_size])
                continue

            candidate = " ".join(current + [sent])
            if len(candidate) > self.chunk_size and current:
                chunks.append(" ".join(current))
                current = self._get_overlap_tail_text(current)
                current.append(sent)
            else:
                current.append(sent)

        if current:
            chunks.append(" ".join(current))

        return chunks or ([" ".join(sentences)] if sentences else [])

    def _get_overlap_tail(self, chunk: list[str]) -> list[str]:
        """Get the trailing paragraphs to keep for overlap."""
        overlap_chars = 0
        tail: list[str] = []
        for para in reversed(chunk):
            need = self.chunk_overlap - overlap_chars
            if need <= 0:
                break
            if len(para) <= need or len(tail) == 0:
                tail.insert(0, para)
                overlap_chars += len(para)
            else:
                # Take partial paragraph
                tail.insert(0, para[-need:])
                break
        return tail

    def _get_overlap_tail_text(self, sentences: list[str]) -> list[str]:
        """Get the trailing sentences to keep for overlap."""
        overlap_chars = 0
        tail: list[str] = []
        for sent in reversed(sentences):
            need = self.chunk_overlap - overlap_chars
            if need <= 0:
                break
            tail.insert(0, sent)
            overlap_chars += len(sent)
        return tail

    def chunk_count(self, text: str) -> int:
        """Estimate number of chunks for the given text."""
        if not text:
            return 0
        return max(1, len(text) // (self.chunk_size - self.chunk_overlap) + 1)

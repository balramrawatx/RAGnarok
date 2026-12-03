"""Recursive text chunker with configurable chunk size and overlap."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from loaders import Document

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class Chunk:
    """A single indexed text chunk ready for embedding and vector storage."""

    id: str
    text: str
    metadata: dict[str, str | int]


def _recursive_split(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Split text down a separator hierarchy until each piece fits within chunk_size."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()]

    parts = text.split(sep)
    if len(parts) == 1:
        return _recursive_split(text, chunk_size, remaining_seps) if remaining_seps else [text]

    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                pieces.append(current)
            if len(part) > chunk_size and remaining_seps:
                pieces.extend(_recursive_split(part, chunk_size, remaining_seps))
                current = ""
            else:
                current = part
    if current.strip():
        pieces.append(current)
    return pieces


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks while respecting paragraph and sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    normalized = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    if not normalized:
        return []

    base_pieces = _recursive_split(normalized, chunk_size, DEFAULT_SEPARATORS)
    if chunk_overlap == 0 or len(base_pieces) <= 1:
        return [piece.strip() for piece in base_pieces if piece.strip()]

    chunks: list[str] = []
    for piece in base_pieces:
        clean_piece = piece.strip()
        if not clean_piece:
            continue
        if not chunks:
            chunks.append(clean_piece)
            continue

        overlap_tail = chunks[-1][-chunk_overlap:].lstrip()
        # Avoid starting overlap mid-word when whitespace is available.
        first_space = overlap_tail.find(" ")
        if 0 < first_space < len(overlap_tail) // 2:
            overlap_tail = overlap_tail[first_space + 1 :]

        combined = f"{overlap_tail}\n{clean_piece}" if overlap_tail else clean_piece
        if len(combined) <= chunk_size:
            chunks.append(combined)
        else:
            # Keep the full clean_piece and prepend as much overlap as fits.
            budget = chunk_size - len(clean_piece) - 1
            if budget > 20 and overlap_tail:
                prefix = overlap_tail[-budget:].lstrip()
                chunks.append(f"{prefix}\n{clean_piece}")
            else:
                chunks.append(clean_piece)

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    """Split Documents into Chunks with deterministic IDs per source."""
    chunks: list[Chunk] = []
    per_source_counter: dict[str, int] = {}

    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        text_chunks = split_text(doc.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        for chunk_text in text_chunks:
            idx = per_source_counter.get(source, 0)
            per_source_counter[source] = idx + 1
            metadata = dict(doc.metadata)
            metadata["chunk_index"] = idx
            chunks.append(
                Chunk(
                    id=f"{source_hash}_{idx}",
                    text=chunk_text,
                    metadata=metadata,
                )
            )

    return chunks

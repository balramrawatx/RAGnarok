"""Gemini embeddings wrapper and persistent ChromaDB vector store."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Callable, Iterable, Protocol, TypeVar

import chromadb
from chromadb.api import ClientAPI
from google import genai
from google.genai import types

from chunker import Chunk

EMBED_BATCH_SIZE = 100
EMBED_BATCH_MAX_CHARS = 40_000

T = TypeVar("T")


def _iter_batches(items: Iterable[T], size_fn: Callable[[T], int]) -> Iterable[list[T]]:
    """Yield batches bounded by both item count and total character length."""
    batch: list[T] = []
    batch_chars = 0
    for item in items:
        item_chars = size_fn(item)
        if batch and (len(batch) >= EMBED_BATCH_SIZE or batch_chars + item_chars > EMBED_BATCH_MAX_CHARS):
            yield batch
            batch = []
            batch_chars = 0
        batch.append(item)
        batch_chars += item_chars
    if batch:
        yield batch


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score and metadata."""

    id: str
    text: str
    metadata: dict[str, str | int]
    score: float


class GeminiEmbedder:
    """Generates embeddings using the unified google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        client: genai.Client | None = None,
        min_interval_seconds: float = 0.75,
    ) -> None:
        if not client and not api_key:
            raise ValueError("A Gemini API key is required for GeminiEmbedder.")
        self.model = model
        self.client = client or genai.Client(api_key=api_key)
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._last_request_at = 0.0

    def _pace_request(self) -> None:
        if self.min_interval_seconds <= 0 or self._last_request_at <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _embed_batch(self, texts: list[str], task_type: str, max_retries: int = 6) -> list[list[float]]:
        if not texts:
            return []
        for attempt in range(max_retries + 1):
            try:
                self._pace_request()
                self._last_request_at = time.monotonic()
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                return [list(emb.values) for emb in response.embeddings]
            except Exception as exc:
                msg = str(exc)
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if not is_rate_limit or attempt >= max_retries:
                    raise
                delay = self._extract_retry_delay(msg, default_delay=min(60.0, 15.0 * (attempt + 1)))
                time.sleep(delay)
        return []

    @staticmethod
    def _extract_retry_delay(error_message: str, default_delay: float = 20.0) -> float:
        match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_message, re.IGNORECASE)
        if match:
            return float(match.group(1)) + 1.5
        match = re.search(r"'retryDelay':\s*'(\d+)s'", error_message)
        if match:
            return float(match.group(1)) + 1.5
        return default_delay

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in size- and char-bounded batches."""
        vectors: list[list[float]] = []
        for batch in _iter_batches(texts, len):
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        if not vectors:
            raise RuntimeError("Gemini embedding API returned no vector for query.")
        return vectors[0]


class ChromaVectorStore:
    """Persistent ChromaDB store for chunk embeddings and metadata."""

    def __init__(
        self,
        embedder: Embedder,
        persist_dir: str = "./chroma_db",
        collection_name: str = "rag_documents",
        client: ClientAPI | None = None,
    ) -> None:
        self.embedder = embedder
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.client = client or chromadb.PersistentClient(path=persist_dir)
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return self.collection.count()

    def delete_source(self, source: str) -> None:
        """Delete all chunks associated with a given source path or URL."""
        if self.count() == 0:
            return
        self.collection.delete(where={"source": source})

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        """Replace existing chunks for affected sources and upsert new chunks incrementally."""
        if not chunks:
            return 0

        sources = {str(chunk.metadata.get("source", "")) for chunk in chunks if chunk.metadata.get("source")}
        for source in sources:
            self.delete_source(source)

        total_upserted = 0
        for batch in _iter_batches(chunks, lambda c: len(c.text)):
            total_upserted += self._upsert_batch(batch)
        return total_upserted

    def _upsert_batch(self, batch: list[Chunk]) -> int:
        embeddings = self.embedder.embed_documents([c.text for c in batch])
        self.collection.upsert(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[dict(c.metadata) for c in batch],
            embeddings=embeddings,
        )
        return len(batch)

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve the top-k most similar chunks for a user query."""
        total = self.count()
        if total == 0 or not query_text.strip():
            return []

        query_vector = self.embedder.embed_query(query_text)
        n_results = min(max(top_k, 1), total)
        raw = self.collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, distances):
            score = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=doc_text or "",
                    metadata=dict(meta or {}),
                    score=score,
                )
            )
        return results

    def list_sources(self) -> list[dict[str, str | int]]:
        """Return summary rows for each indexed source (source, file_type, chunks)."""
        if self.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        summary: dict[str, dict[str, str | int]] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            entry = summary.setdefault(
                source,
                {
                    "source": source,
                    "title": str(meta.get("title", source)),
                    "file_type": str(meta.get("file_type", "unknown")),
                    "chunks": 0,
                },
            )
            entry["chunks"] = int(entry["chunks"]) + 1
        return sorted(summary.values(), key=lambda row: str(row["source"]))

    def clear(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self._get_or_create_collection()

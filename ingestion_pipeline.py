"""Document ingestion pipeline orchestrating loading, chunking, and vector indexing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from typing import Callable, Iterable, TypeVar

from chunker import chunk_documents
from config import RAGConfig
from loaders import Document, iter_supported_files, load_bytes, load_file, load_url
from vector_store import ChromaVectorStore, GeminiEmbedder

T = TypeVar("T")


@dataclass
class IngestionResult:
    """Summary of an ingestion run."""

    sources_processed: int = 0
    documents_loaded: int = 0
    chunks_indexed: int = 0
    errors: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Coordinates document parsing, text chunking, and ChromaDB indexing."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _index_documents(self, docs: list[Document]) -> int:
        if not docs:
            return 0
        chunks = chunk_documents(
            docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return self.vector_store.upsert_chunks(chunks)

    def _ingest_items(
        self,
        items: Iterable[tuple[str, T]],
        loader: Callable[[T], list[Document]],
        result: IngestionResult | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> IngestionResult:
        res = result or IngestionResult()
        for label, item in items:
            try:
                docs = loader(item)
                if not docs:
                    res.errors.append(f"{label}: no readable text found.")
                    continue
                indexed = self._index_documents(docs)
                res.sources_processed += 1
                res.documents_loaded += len(docs)
                res.chunks_indexed += indexed
                if on_progress:
                    on_progress(f"Indexed {label}: {indexed} chunks")
            except Exception as exc:
                res.errors.append(f"{label}: {exc}")
                if on_progress:
                    on_progress(f"Failed {label}: {exc}")
        return res

    def ingest_uploaded_files(self, files: list[tuple[str, bytes]]) -> IngestionResult:
        """Ingest in-memory uploaded files as (filename, raw_bytes) pairs."""
        return self._ingest_items(
            ((name, (name, raw)) for name, raw in files),
            loader=lambda pair: load_bytes(pair[1], filename=pair[0], source_name=pair[0]),
        )

    def ingest_paths(
        self,
        paths: list[str | Path],
        skip_existing: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> IngestionResult:
        """Ingest local files and/or directories recursively."""
        result = IngestionResult()
        target_files: list[Path] = []

        for raw_path in paths:
            path = Path(raw_path)
            if path.is_dir():
                target_files.extend(iter_supported_files(path))
            elif path.is_file():
                target_files.append(path)
            else:
                result.errors.append(f"{raw_path}: path does not exist.")

        if skip_existing:
            existing = {s["source"] for s in self.vector_store.list_sources()}
            filtered: list[Path] = []
            for fp in target_files:
                if str(fp) in existing:
                    if on_progress:
                        on_progress(f"Skipped (already indexed): {fp}")
                else:
                    filtered.append(fp)
            target_files = filtered

        return self._ingest_items(
            ((str(fp), fp) for fp in target_files),
            loader=load_file,
            result=result,
            on_progress=on_progress,
        )

    def ingest_urls(self, urls: list[str]) -> IngestionResult:
        """Ingest one or more HTTP/HTTPS web URLs."""
        clean_urls = [u.strip() for u in urls if u.strip()]
        return self._ingest_items(
            ((url, url) for url in clean_urls),
            loader=load_url,
        )


def build_default_pipeline(api_key: str | None = None) -> IngestionPipeline:
    """Create an IngestionPipeline configured from environment settings."""
    cfg = RAGConfig.from_env()
    key = (api_key or cfg.gemini_api_key).strip()
    embedder = GeminiEmbedder(api_key=key, model=cfg.embedding_model)
    store = ChromaVectorStore(
        embedder=embedder,
        persist_dir=cfg.chroma_persist_dir,
        collection_name=cfg.collection_name,
    )
    return IngestionPipeline(
        vector_store=store,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest files, folders, or URLs into ChromaDB.")
    parser.add_argument("--path", action="append", default=[], help="Local file or directory path to ingest.")
    parser.add_argument("--url", action="append", default=[], help="Web URL to fetch and ingest.")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Characters per chunk (default: 1000).")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in chars (default: 200).")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip local paths that are already indexed in ChromaDB.",
    )
    args = parser.parse_args()

    if not args.path and not args.url:
        parser.error("Provide at least one --path or --url to ingest.")

    pipeline = build_default_pipeline()
    pipeline.chunk_size = args.chunk_size
    pipeline.chunk_overlap = args.chunk_overlap

    if args.path:
        res = pipeline.ingest_paths(
            args.path,
            skip_existing=args.skip_existing,
            on_progress=lambda msg: print(msg, flush=True),
        )
        print(
            f"Paths: {res.sources_processed} sources, {res.documents_loaded} docs, "
            f"{res.chunks_indexed} chunks indexed."
        )
        for err in res.errors:
            print(f"  [ERROR] {err}")

    if args.url:
        res = pipeline.ingest_urls(args.url)
        print(
            f"URLs: {res.sources_processed} sources, {res.documents_loaded} docs, "
            f"{res.chunks_indexed} chunks indexed."
        )
        for err in res.errors:
            print(f"  [ERROR] {err}")


if __name__ == "__main__":
    main()

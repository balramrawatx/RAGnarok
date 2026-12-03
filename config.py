"""Configuration settings for the Gemini + ChromaDB RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RAGConfig:
    """Centralized configuration for embeddings, vector store, chunking, and generation."""

    gemini_api_key: str = ""
    generation_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    chroma_persist_dir: str = str(PROJECT_ROOT / "chroma_db")
    collection_name: str = "rag_documents"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    temperature: float = 0.2

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "RAGConfig":
        """Load configuration from environment variables and optional .env file."""
        load_dotenv(dotenv_path=env_file or (PROJECT_ROOT / ".env"), override=False)
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            generation_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001",
            llm_provider=(os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
            groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
            or "https://api.groq.com/openai/v1",
            chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db")).strip()
            or str(PROJECT_ROOT / "chroma_db"),
            collection_name=os.getenv("CHROMA_COLLECTION_NAME", "rag_documents").strip() or "rag_documents",
        )

"""Retrieval-Augmented Generation (RAG) query engine powered by Gemini and ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from google import genai
from google.genai import types
from openai import OpenAI

from vector_store import ChromaVectorStore, RetrievedChunk

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

SYSTEM_INSTRUCTION = """You are a precise, helpful RAG assistant.
Answer the user's question strictly based on the retrieved context provided below.
Cite supporting sources inline using bracketed numbers like [1] or [2] that match the context entries.
If the retrieved context does not contain enough information to answer, clearly state what is missing rather than guessing."""

EMPTY_KB_MESSAGE = (
    "Your knowledge base is currently empty. Upload documents, add web URLs, or ingest a local folder "
    "from the sidebar first."
)


@dataclass(frozen=True)
class RAGResponse:
    """Generated answer alongside the retrieved source chunks."""

    answer: str
    sources: list[RetrievedChunk]


class RAGEngine:
    """Combines ChromaDB semantic retrieval with Gemini or Groq grounded generation."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        api_key: str = "",
        generation_model: str = "gemini-2.5-flash",
        client: Any | None = None,
        provider: str = "gemini",
        base_url: str = GROQ_BASE_URL,
    ) -> None:
        normalized_provider = provider.strip().lower() or "gemini"
        if normalized_provider not in {"gemini", "groq"}:
            raise ValueError(f"Unsupported LLM provider: {provider!r}. Expected 'gemini' or 'groq'.")
        if not client and not api_key:
            label = "Groq" if normalized_provider == "groq" else "Gemini"
            raise ValueError(f"A {label} API key is required for RAGEngine.")

        self.vector_store = vector_store
        self.provider = normalized_provider
        self.generation_model = generation_model
        if client is not None:
            self.client = client
        elif normalized_provider == "groq":
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        sections: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page")
            location = f"{source} (page {page})" if page is not None else str(source)
            sections.append(f"[{idx}] Source: {location} | Score: {chunk.score:.3f}\n{chunk.text}")
        return "\n\n---\n\n".join(sections)

    @staticmethod
    def _format_history(chat_history: list[dict[str, str]] | None) -> str:
        if not chat_history:
            return ""
        recent = chat_history[-6:]
        lines = [f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '')}" for msg in recent]
        return "Recent conversation:\n" + "\n".join(lines) + "\n\n"

    def _build_prompt(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        chat_history: list[dict[str, str]] | None = None,
    ) -> str:
        context_block = self._format_context(chunks)
        history_block = self._format_history(chat_history)
        return (
            f"{history_block}"
            f"Retrieved Context:\n{context_block}\n\n"
            f"User Question: {question}"
        )

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve relevant document chunks from ChromaDB."""
        return self.vector_store.query(question, top_k=top_k)

    def answer(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.2,
        chat_history: list[dict[str, str]] | None = None,
        model: str | None = None,
    ) -> RAGResponse:
        """Retrieve context and generate a grounded answer."""
        chunks = self.retrieve(question, top_k=top_k)
        if not chunks:
            return RAGResponse(answer=EMPTY_KB_MESSAGE, sources=[])

        prompt = self._build_prompt(question, chunks, chat_history=chat_history)
        target_model = model or self.generation_model
        if self.provider == "groq":
            response = self.client.chat.completions.create(
                model=target_model,
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
            )
            text = response.choices[0].message.content or "" if response.choices else ""
            return RAGResponse(answer=text, sources=chunks)

        response = self.client.models.generate_content(
            model=target_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temperature,
            ),
        )
        return RAGResponse(answer=response.text or "", sources=chunks)

    def answer_stream(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.2,
        chat_history: list[dict[str, str]] | None = None,
        model: str | None = None,
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        """Retrieve context and stream the grounded answer chunk by chunk."""
        chunks = self.retrieve(question, top_k=top_k)
        if not chunks:
            return [], iter([EMPTY_KB_MESSAGE])

        prompt = self._build_prompt(question, chunks, chat_history=chat_history)
        target_model = model or self.generation_model
        if self.provider == "groq":
            stream = self.client.chat.completions.create(
                model=target_model,
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                stream=True,
            )

            def _iter_groq_text() -> Iterator[str]:
                for event in stream:
                    if not getattr(event, "choices", None):
                        continue
                    delta = getattr(event.choices[0], "delta", None)
                    content = getattr(delta, "content", None)
                    if content:
                        yield content

            return chunks, _iter_groq_text()

        stream = self.client.models.generate_content_stream(
            model=target_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temperature,
            ),
        )

        def _iter_text() -> Iterator[str]:
            for event in stream:
                if getattr(event, "text", None):
                    yield event.text

        return chunks, _iter_text()

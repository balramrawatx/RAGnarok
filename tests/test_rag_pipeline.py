"""Unit and integration tests for the Gemini + ChromaDB RAG pipeline."""

from __future__ import annotations

import hashlib
import io
import math
from types import SimpleNamespace

import chromadb
import pytest
from docx import Document as DocxDocument

from chunker import chunk_documents, split_text
from ingestion_pipeline import IngestionPipeline
from loaders import Document, iter_supported_files, load_bytes, load_url
from rag_engine import EMPTY_KB_MESSAGE, RAGEngine
from vector_store import ChromaVectorStore


class FakeEmbedder:
    """Deterministic lightweight embedder for offline ChromaDB testing."""

    DIM = 32

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self.DIM
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _make_minimal_pdf_bytes(text: str) -> bytes:
    """Construct a minimal valid single-page PDF containing the given ASCII text."""
    stream_data = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1")
            + stream_data
            + b"\nendstream endobj\n"
        ),
    ]
    buffer = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buffer))
        buffer.extend(obj)
    xref_pos = len(buffer)
    buffer.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buffer.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buffer.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(buffer)


def test_load_bytes_text_and_csv():
    md_docs = load_bytes(b"# Title\n\nHello world.", "notes.md")
    assert len(md_docs) == 1
    assert md_docs[0].metadata["file_type"] == "md"
    assert "Hello world." in md_docs[0].text

    csv_docs = load_bytes(b"name,role\nAlice,Engineer\nBob,Designer", "team.csv")
    assert len(csv_docs) == 1
    assert "name: Alice | role: Engineer" in csv_docs[0].text
    assert "name: Bob | role: Designer" in csv_docs[0].text


def test_load_bytes_docx():
    doc = DocxDocument()
    doc.add_paragraph("Project Alpha architecture summary.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "ChromaDB"
    buf = io.BytesIO()
    doc.save(buf)

    docs = load_bytes(buf.getvalue(), "spec.docx")
    assert len(docs) == 1
    assert "Project Alpha architecture summary." in docs[0].text
    assert "Component | ChromaDB" in docs[0].text


def test_load_bytes_pdf():
    pdf_bytes = _make_minimal_pdf_bytes("Gemini RAG test page")
    docs = load_bytes(pdf_bytes, "sample.pdf")
    assert len(docs) == 1
    assert docs[0].metadata["page"] == 1
    assert "Gemini RAG test page" in docs[0].text


def test_load_bytes_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_bytes(b"binary", "archive.zip")


def test_load_url_strips_boilerplate_and_validates_scheme(monkeypatch):
    with pytest.raises(ValueError, match="Invalid URL"):
        load_url("ftp://example.com/file")

    html = (
        "<html><head><title>Test Page</title><style>body{color:red}</style></head>"
        "<body><nav>Menu</nav><main><p>Vector databases store embeddings.</p></main>"
        "<script>alert(1)</script><footer>Copyright</footer></body></html>"
    )

    class MockResponse:
        text = html
        content = html.encode("utf-8")
        headers = {"Content-Type": "text/html; charset=utf-8"}

        def raise_for_status(self):
            return None

    monkeypatch.setattr("loaders.requests.get", lambda *args, **kwargs: MockResponse())
    docs = load_url("https://example.com/rag")
    assert len(docs) == 1
    assert docs[0].metadata["title"] == "Test Page"
    assert docs[0].metadata["file_type"] == "web"
    assert "Vector databases store embeddings." in docs[0].text
    assert "alert(1)" not in docs[0].text
    assert "Menu" not in docs[0].text


def test_iter_supported_files_skips_ignored_dirs(tmp_path):
    (tmp_path / "doc.md").write_text("hello", encoding="utf-8")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "skip.txt").write_text("skip", encoding="utf-8")
    (tmp_path / "chroma_db").mkdir()
    (tmp_path / "chroma_db" / "skip.md").write_text("skip", encoding="utf-8")

    files = iter_supported_files(tmp_path)
    assert [f.name for f in files] == ["doc.md"]


def test_split_text_and_chunk_documents():
    text = ("Paragraph one about embeddings and retrieval.\n\n" * 10).strip()
    chunks = split_text(text, chunk_size=120, chunk_overlap=25)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)

    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, chunk_overlap=100)

    docs = [
        Document(text="Page one content. " * 10, metadata={"source": "report.pdf", "page": 1}),
        Document(text="Page two content. " * 10, metadata={"source": "report.pdf", "page": 2}),
    ]
    doc_chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=20)
    ids = [c.id for c in doc_chunks]
    assert len(ids) == len(set(ids))


def test_chroma_store_and_ingestion_pipeline(tmp_path):
    store = ChromaVectorStore(
        embedder=FakeEmbedder(),
        persist_dir=str(tmp_path / "db"),
        collection_name="test_rag",
        client=chromadb.EphemeralClient(),
    )
    pipeline = IngestionPipeline(vector_store=store, chunk_size=200, chunk_overlap=40)

    res = pipeline.ingest_uploaded_files(
        [
            ("animals.txt", b"Dolphins are intelligent marine mammals that use echolocation."),
            ("space.md", b"Saturn has prominent icy rings and dozens of moons including Titan."),
        ]
    )
    assert res.sources_processed == 2
    assert res.chunks_indexed == 2
    assert res.errors == []

    hits = store.query("Which marine mammal uses echolocation?", top_k=2)
    assert len(hits) == 2
    assert hits[0].metadata["source"] == "animals.txt"

    # Re-ingest animals.txt with updated text and verify old chunks are replaced cleanly.
    pipeline.ingest_uploaded_files([("animals.txt", b"Octopuses have three hearts.")])
    updated_hits = store.query("three hearts", top_k=2)
    assert updated_hits[0].metadata["source"] == "animals.txt"
    assert "Octopuses" in updated_hits[0].text
    assert store.count() == 2

    sources = store.list_sources()
    assert [s["source"] for s in sources] == ["animals.txt", "space.md"]

    store.delete_source("animals.txt")
    assert store.count() == 1
    store.clear()
    assert store.count() == 0


def test_rag_engine_empty_and_grounded_answer(tmp_path):
    store = ChromaVectorStore(
        embedder=FakeEmbedder(),
        persist_dir=str(tmp_path / "db"),
        collection_name="test_engine",
        client=chromadb.EphemeralClient(),
    )

    class MockModels:
        def __init__(self):
            self.last_call = None

        def generate_content(self, model, contents, config):
            self.last_call = {"model": model, "contents": contents, "config": config}
            return SimpleNamespace(text="Titan orbits Saturn [1].")

        def generate_content_stream(self, model, contents, config):
            self.last_call = {"model": model, "contents": contents, "config": config}
            yield SimpleNamespace(text="Titan ")
            yield SimpleNamespace(text="orbits Saturn [1].")

    mock_models = MockModels()
    mock_client = SimpleNamespace(models=mock_models)
    engine = RAGEngine(vector_store=store, client=mock_client)

    empty_res = engine.answer("What is Titan?")
    assert empty_res.answer == EMPTY_KB_MESSAGE
    assert empty_res.sources == []
    assert mock_models.last_call is None

    pipeline = IngestionPipeline(vector_store=store)
    pipeline.ingest_uploaded_files([("space.md", b"Titan is the largest moon of Saturn.")])

    res = engine.answer("What is Titan?", chat_history=[{"role": "user", "content": "Tell me about planets."}])
    assert res.answer == "Titan orbits Saturn [1]."
    assert len(res.sources) == 1
    assert "Titan is the largest moon of Saturn." in mock_models.last_call["contents"]

    sources, stream = engine.answer_stream("What is Titan?")
    assert len(sources) == 1
    assert "".join(stream) == "Titan orbits Saturn [1]."


def test_rag_engine_groq_answer_and_stream() -> None:
    store = ChromaVectorStore(
        embedder=FakeEmbedder(),
        collection_name="test_rag_groq",
        client=chromadb.EphemeralClient(),
    )

    class MockCompletions:
        def __init__(self):
            self.last_call = None

        def create(self, model, messages, temperature, stream=False):
            self.last_call = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "stream": stream,
            }
            if stream:
                return iter(
                    [
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Groq "))]),
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="answer [1]."))]),
                    ]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Groq answer [1]."))]
            )

    mock_completions = MockCompletions()
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=mock_completions))
    engine = RAGEngine(
        vector_store=store,
        generation_model="llama-3.3-70b-versatile",
        client=mock_client,
        provider="groq",
    )

    pipeline = IngestionPipeline(vector_store=store)
    pipeline.ingest_uploaded_files([("groq.md", b"Groq runs fast LLM inference.")])

    res = engine.answer("What does Groq do?")
    assert res.answer == "Groq answer [1]."
    assert len(res.sources) == 1
    assert mock_completions.last_call["model"] == "llama-3.3-70b-versatile"
    assert "Groq runs fast LLM inference." in mock_completions.last_call["messages"][1]["content"]

    sources, stream = engine.answer_stream("What does Groq do?")
    assert len(sources) == 1
    assert "".join(stream) == "Groq answer [1]."

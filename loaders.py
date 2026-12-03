"""Document loaders for text, Markdown, PDF, DOCX, CSV, JSON, logs, SQLite DBs, and web URLs."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".csv", ".log", ".json", ".db"}
IGNORED_DIRS = {"venv", ".venv", "__pycache__", ".git", "chroma_db", ".pytest_cache"}


@dataclass(frozen=True)
class Document:
    """Extracted document text paired with source metadata."""

    text: str
    metadata: dict[str, str | int] = field(default_factory=dict)


def _clean_text(text: str) -> str:
    """Normalize line endings and trim trailing whitespace per line."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    return "\n".join(lines).strip()


def _load_text(raw_bytes: bytes, source_name: str, file_type: str) -> list[Document]:
    text = _clean_text(raw_bytes.decode("utf-8", errors="replace"))
    if not text:
        return []
    return [
        Document(
            text=text,
            metadata={"source": source_name, "file_type": file_type, "title": Path(source_name).name},
        )
    ]


def _load_pdf(raw_bytes: bytes, source_name: str, file_type: str) -> list[Document]:
    reader = PdfReader(io.BytesIO(raw_bytes))
    docs: list[Document] = []
    title = Path(source_name).name if not source_name.startswith(("http://", "https://")) else source_name
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = _clean_text(page.extract_text() or "")
        if extracted:
            docs.append(
                Document(
                    text=extracted,
                    metadata={
                        "source": source_name,
                        "file_type": file_type,
                        "title": title,
                        "page": page_num,
                    },
                )
            )
    return docs


def _load_docx(raw_bytes: bytes, source_name: str, file_type: str) -> list[Document]:
    doc = DocxDocument(io.BytesIO(raw_bytes))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = _clean_text("\n\n".join(parts))
    if not text:
        return []
    return [
        Document(
            text=text,
            metadata={"source": source_name, "file_type": file_type, "title": Path(source_name).name},
        )
    ]


def _load_csv(raw_bytes: bytes, source_name: str, file_type: str) -> list[Document]:
    decoded = raw_bytes.decode("utf-8", errors="replace").strip()
    if not decoded:
        return []
    stream = io.StringIO(decoded)
    rows = list(csv.reader(stream))
    if not rows:
        return []

    headers = [h.strip() for h in rows[0]]
    formatted_rows: list[str] = []
    data_rows = rows[1:] if len(rows) > 1 else rows
    use_headers = len(rows) > 1 and any(headers)

    for row_idx, row in enumerate(data_rows, start=1):
        if not any(cell.strip() for cell in row):
            continue
        if use_headers and len(data_rows) <= 25:
            pairs = [
                f"{headers[i] if i < len(headers) and headers[i] else f'col_{i + 1}'}: {val.strip()}"
                for i, val in enumerate(row)
                if val.strip()
            ]
            if pairs:
                formatted_rows.append(f"Row {row_idx}: " + " | ".join(pairs))
        elif use_headers:
            if (len(formatted_rows) % 50) == 0:
                formatted_rows.append("Columns: " + " | ".join(headers))
            formatted_rows.append(" | ".join(cell.strip() for cell in row))
        else:
            formatted_rows.append(" | ".join(cell.strip() for cell in row if cell.strip()))

    text = _clean_text("\n".join(formatted_rows))
    if not text:
        return []
    return [
        Document(
            text=text,
            metadata={"source": source_name, "file_type": file_type, "title": Path(source_name).name},
        )
    ]


def _format_json_value(value: Any) -> str:
    if isinstance(value, list):
        items = [str(v).strip() for v in value if v is not None and str(v).strip()]
        return ", ".join(items)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _format_json_record(record: Any, index: int | None = None, compact: bool = False) -> str:
    if isinstance(record, dict):
        lines: list[str] = []
        for key, val in record.items():
            if val is None or val == "" or val == []:
                continue
            formatted = _format_json_value(val)
            if formatted:
                lines.append(f"{key}: {formatted}")
        if not lines:
            return ""
        if compact:
            return " | ".join(lines)
        header = f"Record {index}:\n" if index is not None else ""
        return header + "\n".join(lines)
    text = _format_json_value(record)
    if not text:
        return ""
    if compact:
        return text
    return f"Record {index}: {text}" if index is not None else text


def _load_json(raw_bytes: bytes, source_name: str, file_type: str) -> list[Document]:
    decoded = raw_bytes.decode("utf-8", errors="replace").strip()
    if not decoded:
        return []

    parsed: Any
    try:
        parsed = json.loads(decoded)
    except json.JSONDecodeError:
        # Fallback to NDJSON / JSON Lines (one JSON object per non-empty line).
        parsed = [json.loads(line) for line in decoded.splitlines() if line.strip()]

    if isinstance(parsed, list):
        compact = len(parsed) > 50
        blocks = [
            block
            for idx, item in enumerate(parsed, start=1)
            if (block := _format_json_record(item, index=idx, compact=compact))
        ]
        sep = "\n" if compact else "\n\n"
        text = _clean_text(sep.join(blocks))
    elif isinstance(parsed, dict):
        text = _clean_text(_format_json_record(parsed))
    else:
        text = _clean_text(str(parsed))

    if not text:
        return []
    return [
        Document(
            text=text,
            metadata={"source": source_name, "file_type": file_type, "title": Path(source_name).name},
        )
    ]


def _load_sqlite(raw_bytes: bytes, source_name: str, file_type: str) -> list[Document]:
    if not raw_bytes:
        return []

    docs: list[Document] = []
    db_title = Path(source_name).name
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        conn = sqlite3.connect(tmp.name)
        try:
            cur = conn.cursor()
            tables = [
                row[0]
                for row in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            for table in tables:
                safe_table = table.replace('"', '""')
                col_info = cur.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
                headers = [col[1] for col in col_info]
                rows = cur.execute(f'SELECT * FROM "{safe_table}"').fetchall()
                if not rows:
                    continue

                formatted_rows: list[str] = [f"Table: {table} | Columns: {', '.join(headers)}"]
                for row_idx, row in enumerate(rows, start=1):
                    pairs = [
                        f"{headers[i] if i < len(headers) else f'col_{i + 1}'}: {val}"
                        for i, val in enumerate(row)
                        if val is not None and str(val).strip() != ""
                    ]
                    if pairs:
                        formatted_rows.append(f"Row {row_idx}: " + " | ".join(pairs))

                text = _clean_text("\n".join(formatted_rows))
                if text:
                    docs.append(
                        Document(
                            text=text,
                            metadata={
                                "source": source_name,
                                "file_type": file_type,
                                "title": f"{db_title} ({table})",
                                "table": table,
                            },
                        )
                    )
        finally:
            conn.close()
    return docs


ByteLoader = Callable[[bytes, str, str], list[Document]]

BYTE_LOADERS: dict[str, ByteLoader] = {
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
    ".log": _load_text,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".csv": _load_csv,
    ".json": _load_json,
    ".db": _load_sqlite,
}


def load_bytes(raw_bytes: bytes, filename: str, source_name: str | None = None) -> list[Document]:
    """Load documents from raw file bytes using the filename extension."""
    ext = Path(filename).suffix.lower()
    loader = BYTE_LOADERS.get(ext)
    if loader is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}' for '{filename}'. Supported: {supported}")
    return loader(raw_bytes, source_name or filename, ext.lstrip("."))


def load_file(path: str | Path) -> list[Document]:
    """Load documents from a local file path."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    return load_bytes(file_path.read_bytes(), file_path.name, source_name=str(file_path))


def iter_supported_files(directory: str | Path) -> list[Path]:
    """Recursively list supported files under a directory, skipping virtualenvs and DB folders."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")
    results: list[Path] = []
    for item in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS or part.startswith(".") for part in item.relative_to(root).parts):
            continue
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
            results.append(item)
    return results


def load_url(url: str, timeout: int = 15) -> list[Document]:
    """Fetch and extract readable text from an HTTP/HTTPS web page or remote PDF."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid URL '{url}'. Only http:// and https:// URLs are supported.")

    clean_url = url.strip()
    response = requests.get(
        clean_url,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 (compatible; RAGQuest/1.0)"},
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "application/pdf" in content_type or parsed.path.lower().endswith(".pdf"):
        return _load_pdf(response.content, source_name=clean_url, file_type="pdf")

    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else clean_url
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = _clean_text(soup.get_text(separator="\n"))
    if not text:
        return []
    return [
        Document(
            text=text,
            metadata={"source": clean_url, "file_type": "web", "title": title},
        )
    ]

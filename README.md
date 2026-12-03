# RAG Quest

A modular Retrieval-Augmented Generation (RAG) application built with **Google Gemini (`google-genai`)**, **ChromaDB**, and **Streamlit**.

## Features

- **Multi-format Ingestion**: `.txt`, `.md`, `.pdf`, `.docx`, `.csv`, and HTTP/HTTPS web URLs.
- **Boundary-aware Chunking**: Recursive paragraph/sentence splitting with configurable chunk size and overlap.
- **Persistent Vector Store**: Local ChromaDB (`./chroma_db`) with cosine similarity and per-source replacement/deletion.
- **Grounded Gemini Q&A**: Uses `gemini-embedding-001` for retrieval embeddings and `gemini-2.5-flash` / `gemini-2.5-pro` for streaming answers with inline source citations.
- **Web UI + CLI**: Interactive Streamlit chat interface (`app.py`) and standalone CLI ingestion (`ingestion_pipeline.py`).

## Setup

1. Activate the virtual environment and install dependencies:
   ```bash
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Configure your Gemini API key:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=...
   ```

## Usage

### Run the Streamlit Web UI
```bash
./venv/bin/streamlit run app.py
```

### Run CLI Ingestion
```bash
./venv/bin/python ingestion_pipeline.py --path ./data
./venv/bin/python ingestion_pipeline.py --url https://example.com/article
```

### Run Tests
```bash
./venv/bin/pytest
```

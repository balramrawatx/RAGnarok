# RAG Quest Sample Knowledge Base

## What is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation (RAG) combines an information retrieval component with a generative language model. Instead of relying solely on parameters memorized during pre-training, a RAG system retrieves relevant document chunks from an external knowledge base at query time and injects them into the prompt as grounding context.

## Architecture Overview

1. **Document Ingestion (`loaders.py`)**: Extracts clean text and metadata from `.txt`, `.md`, `.pdf`, `.docx`, `.csv` files and web URLs.
2. **Text Chunking (`chunker.py`)**: Splits long documents into overlapping chunks along paragraph and sentence boundaries so semantic context is preserved across chunk edges.
3. **Vector Indexing (`vector_store.py`)**: Converts chunks into dense embeddings using Gemini's `gemini-embedding-001` model and stores them persistently in ChromaDB using cosine similarity.
4. **Grounded Generation (`rag_engine.py`)**: Embeds the user's question, fetches the top-k matching chunks from ChromaDB, and asks `gemini-2.5-flash` (or `gemini-2.5-pro`) to synthesize an answer with inline `[1]`, `[2]` citations.

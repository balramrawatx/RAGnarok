"""Streamlit web UI for the Gemini + ChromaDB RAG assistant."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import PROJECT_ROOT, RAGConfig
from ingestion_pipeline import IngestionPipeline, IngestionResult
from loaders import SUPPORTED_EXTENSIONS
from rag_engine import RAGEngine
from vector_store import ChromaVectorStore, GeminiEmbedder, RetrievedChunk

st.set_page_config(
    page_title="RAG Quest",
    page_icon=":material/manage_search:",
    layout="wide",
)

SUGGESTIONS = {
    ":blue[:material/summarize:] Summarize the documents": "Summarize the main points from the indexed documents.",
    ":green[:material/lightbulb:] Key concepts": "What are the key concepts and terminology covered in these documents?",
    ":violet[:material/checklist:] Main takeaways": "List the most important takeaways and actionable insights.",
}


@st.cache_resource(show_spinner=False)
def _get_store(
    api_key: str,
    persist_dir: str,
    collection_name: str,
    embedding_model: str,
) -> ChromaVectorStore:
    """Create and cache a ChromaVectorStore instance for the given configuration."""
    embedder = GeminiEmbedder(api_key=api_key, model=embedding_model)
    return ChromaVectorStore(
        embedder=embedder,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_view" not in st.session_state:
        st.session_state.active_view = "Chat"


def _score_badge(score: float) -> str:
    if score >= 0.7:
        return f":green-badge[{score:.3f} match]"
    if score >= 0.4:
        return f":blue-badge[{score:.3f} match]"
    return f":gray-badge[{score:.3f} match]"


def _render_ingestion_result(result: IngestionResult) -> None:
    if result.chunks_indexed > 0:
        st.toast(f"Indexed {result.chunks_indexed} chunk(s)", icon=":material/check_circle:")
        st.success(
            f"Indexed {result.chunks_indexed} chunks across {result.sources_processed} source(s) "
            f"({result.documents_loaded} document section(s)).",
            icon=":material/check_circle:",
        )
    elif not result.errors:
        st.info("No new content was indexed.", icon=":material/info:")
    for err in result.errors:
        st.error(err, icon=":material/error:")


def _render_sources(sources: list[RetrievedChunk]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:", expanded=False):
        for idx, chunk in enumerate(sources, start=1):
            source = str(chunk.metadata.get("source", "unknown"))
            page = chunk.metadata.get("page")
            with st.container(border=True):
                header = st.container(
                    horizontal=True,
                    horizontal_alignment="distribute",
                    vertical_alignment="center",
                )
                with header:
                    page_text = f" · Page {page}" if page is not None else ""
                    st.markdown(f"**[{idx}]** `{source}`{page_text}")
                    st.markdown(_score_badge(chunk.score))
                excerpt = chunk.text[:500] + ("..." if len(chunk.text) > 500 else "")
                st.caption(excerpt)


def _render_sidebar(cfg: RAGConfig) -> tuple[str, str, str, str, int, float, int, int, ChromaVectorStore | None]:
    with st.sidebar:
        st.subheader("Model & retrieval", icon=":material/tune:")

        default_provider = "Groq" if cfg.llm_provider == "groq" else "Gemini"
        provider_label = st.segmented_control(
            "LLM provider",
            options=["Groq", "Gemini"],
            default=default_provider,
            selection_mode="single",
            required=True,
            width="stretch",
        )
        provider = (provider_label or default_provider).lower()

        if provider == "groq":
            groq_models = [
                "openai/gpt-oss-120b",
                "qwen/qwen3.8-27b",
                "openai/gpt-oss-20b",
            ]
            if cfg.groq_model and cfg.groq_model not in groq_models:
                groq_models.insert(0, cfg.groq_model)
            model_choice = st.selectbox(
                "Generation model",
                options=groq_models,
                index=groq_models.index(cfg.groq_model) if cfg.groq_model in groq_models else 0,
            )
        else:
            gemini_models = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.5-pro"]
            if cfg.generation_model and cfg.generation_model not in gemini_models:
                gemini_models.insert(0, cfg.generation_model)
            model_choice = st.selectbox(
                "Generation model",
                options=gemini_models,
                index=gemini_models.index(cfg.generation_model) if cfg.generation_model in gemini_models else 0,
            )

        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=12, value=cfg.top_k)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=cfg.temperature, step=0.05)

        needs_key = not cfg.gemini_api_key or (provider == "groq" and not cfg.groq_api_key)
        with st.expander("API keys", icon=":material/key:", expanded=needs_key):
            api_key = st.text_input(
                "Gemini API key (embeddings)",
                value=cfg.gemini_api_key,
                type="password",
                help="Used for Gemini embeddings (and Gemini generation if selected). Loaded from GEMINI_API_KEY.",
            ).strip()

            if provider == "groq":
                llm_api_key = st.text_input(
                    "Groq API key",
                    value=cfg.groq_api_key,
                    type="password",
                    help="Loaded automatically from GROQ_API_KEY in .env or your shell environment.",
                ).strip()
            else:
                llm_api_key = api_key

            if api_key and llm_api_key:
                st.markdown(":green-badge[Credentials ready]")
            else:
                st.markdown(":orange-badge[Key required]")

        with st.expander("Chunking settings", icon=":material/content_cut:", expanded=False):
            chunk_size = st.number_input(
                "Chunk size (chars)",
                min_value=200,
                max_value=4000,
                value=cfg.chunk_size,
                step=100,
            )
            chunk_overlap = st.number_input(
                "Chunk overlap (chars)",
                min_value=0,
                max_value=int(chunk_size) - 50,
                value=min(cfg.chunk_overlap, int(chunk_size) - 50),
                step=50,
            )

        store: ChromaVectorStore | None = None
        if api_key:
            store = _get_store(
                api_key=api_key,
                persist_dir=str(cfg.chroma_persist_dir),
                collection_name=cfg.collection_name,
                embedding_model=cfg.embedding_model,
            )

        st.space("small")
        with st.container(border=True):
            st.caption("Knowledge base")
            if store is None:
                st.markdown(":orange-badge[Gemini key needed]")
            else:
                sources = store.list_sources()
                st.markdown(f"**{store.count()}** chunks · **{len(sources)}** source(s)")
            if st.button(
                "Manage knowledge base",
                icon=":material/database:",
                width="stretch",
                type="secondary",
            ):
                st.session_state.active_view = "Knowledge base"
                st.rerun()

    return api_key, llm_api_key, provider, model_choice, top_k, temperature, int(chunk_size), int(chunk_overlap), store


def _render_knowledge_base_view(
    cfg: RAGConfig,
    api_key: str,
    store: ChromaVectorStore | None,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    if not api_key or store is None:
        st.warning(
            "Enter your Gemini API key in the sidebar (or set `GEMINI_API_KEY` in `.env`) to ingest and manage documents.",
            title="Gemini API key required",
            icon=":material/key:",
        )
        return

    sources = store.list_sources()
    total_chunks = store.count()

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Indexed chunks", total_chunks, icon=":material/segment:", border=True)
    col_m2.metric("Active sources", len(sources), icon=":material/description:", border=True)
    col_m3.metric("Embedding model", cfg.embedding_model, icon=":material/hub:", border=True)

    st.space("small")

    pipeline = IngestionPipeline(
        vector_store=store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    col_ingest, col_sources = st.columns([1.15, 1], gap="large")

    with col_ingest:
        with st.container(border=True):
            st.subheader("Add sources", icon=":material/add_circle:")
            tab_files, tab_urls, tab_folder = st.tabs(
                [
                    ":material/upload_file: Upload files",
                    ":material/link: Web URLs",
                    ":material/folder: Local folder",
                ]
            )

            with tab_files:
                uploaded = st.file_uploader(
                    "Upload documents",
                    type=sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS),
                    accept_multiple_files=True,
                )
                if st.button(
                    "Ingest uploaded files",
                    type="primary",
                    icon=":material/upload:",
                    width="stretch",
                    disabled=not uploaded,
                ):
                    with st.spinner("Parsing, chunking, and embedding files..."):
                        payload = [(f.name, f.getvalue()) for f in uploaded]
                        res = pipeline.ingest_uploaded_files(payload)
                    _render_ingestion_result(res)

            with tab_urls:
                urls_text = st.text_area(
                    "Web URLs (one per line)",
                    placeholder="https://example.com/docs",
                    height=120,
                )
                if st.button(
                    "Ingest URLs",
                    type="primary",
                    icon=":material/link:",
                    width="stretch",
                    disabled=not urls_text.strip(),
                ):
                    with st.spinner("Fetching and embedding web pages..."):
                        res = pipeline.ingest_urls(urls_text.splitlines())
                    _render_ingestion_result(res)

            with tab_folder:
                default_data_dir = str(PROJECT_ROOT / "data")
                folder_input = st.text_input("Local folder path", value=default_data_dir)
                if st.button(
                    "Ingest folder",
                    type="primary",
                    icon=":material/folder_open:",
                    width="stretch",
                    disabled=not folder_input.strip(),
                ):
                    target = Path(folder_input.strip())
                    with st.spinner(f"Ingesting {target}..."):
                        res = pipeline.ingest_paths([target])
                    _render_ingestion_result(res)

    with col_sources:
        with st.container(border=True):
            list_header = st.container(
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
            )
            with list_header:
                st.subheader("Indexed sources", icon=":material/library_books:")
                if sources:
                    with st.popover("Clear all", icon=":material/delete_sweep:"):
                        st.caption("Remove all indexed chunks from ChromaDB?")
                        if st.button("Confirm clear", type="primary", width="stretch"):
                            store.clear()
                            st.toast("Knowledge base cleared", icon=":material/delete_sweep:")
                            st.rerun()

            if not sources:
                st.caption("No documents indexed yet. Add files, URLs, or a local folder on the left.")
            else:
                for row in sources:
                    row_bar = st.container(
                        horizontal=True,
                        horizontal_alignment="distribute",
                        vertical_alignment="center",
                    )
                    with row_bar:
                        st.markdown(f"`{row['title']}`  :gray-badge[{row['chunks']} chunks]")
                        if st.button(
                            "",
                            key=f"del_{row['source']}",
                            icon=":material/delete:",
                            type="tertiary",
                            help=f"Remove {row['source']}",
                        ):
                            store.delete_source(str(row["source"]))
                            st.toast(f"Removed {row['title']}", icon=":material/delete:")
                            st.rerun()


def _render_chat_view(
    cfg: RAGConfig,
    api_key: str,
    llm_api_key: str,
    provider: str,
    model_choice: str,
    top_k: int,
    temperature: float,
    chunk_size: int,
    chunk_overlap: int,
    store: ChromaVectorStore | None,
) -> None:
    kb_count = store.count() if store is not None else 0

    if not st.session_state.messages:
        with st.container(border=True):
            st.subheader("Ask your knowledge base", icon=":material/auto_awesome:")
            if kb_count == 0:
                st.caption(
                    "Your knowledge base is empty. Index the sample `data/` folder below or add your own "
                    "documents, URLs, and folders in the **Knowledge base** view."
                )
                action_row = st.container(horizontal=True, vertical_alignment="center")
                with action_row:
                    if store is not None and st.button(
                        "Index sample data/ folder",
                        type="primary",
                        icon=":material/folder_open:",
                    ):
                        pipeline = IngestionPipeline(
                            vector_store=store,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                        with st.spinner("Indexing sample documents..."):
                            res = pipeline.ingest_paths([PROJECT_ROOT / "data"])
                        _render_ingestion_result(res)
                        st.rerun()
                    if st.button("Open knowledge base", icon=":material/database:"):
                        st.session_state.active_view = "Knowledge base"
                        st.rerun()
            else:
                st.caption(
                    f"Ready to answer questions grounded in **{kb_count}** indexed chunk(s). "
                    "Try a suggested prompt below or ask your own."
                )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                _render_sources(message["sources"])

    prompt = st.chat_input("Ask a question about your documents...", submit_mode="stop")

    if not st.session_state.messages and kb_count > 0:
        suggestions_slot = st.empty()
        selected = suggestions_slot.pills(
            "Suggested prompts",
            options=list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
        )
        if selected:
            prompt = SUGGESTIONS[selected]
        if prompt:
            suggestions_slot.empty()

    if prompt:
        if not api_key or store is None:
            st.error("Please provide a valid Gemini API key in the sidebar first.", icon=":material/key:")
            return
        if provider == "groq" and not llm_api_key:
            st.error(
                "Please provide a valid Groq API key in the sidebar (or set `GROQ_API_KEY` in `.env`).",
                icon=":material/key:",
            )
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history_for_prompt = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        engine = RAGEngine(
            vector_store=store,
            api_key=llm_api_key,
            generation_model=model_choice,
            provider=provider,
            base_url=cfg.groq_base_url,
        )

        with st.chat_message("assistant"):
            with st.status(":shimmer[Searching knowledge base...]", type="step") as status:
                retrieved_sources, text_stream = engine.answer_stream(
                    question=prompt,
                    top_k=top_k,
                    temperature=temperature,
                    chat_history=history_for_prompt,
                    model=model_choice,
                )
                status.update(
                    label=f"Retrieved {len(retrieved_sources)} relevant source(s)",
                    state="complete",
                )

            full_answer = st.write_stream(text_stream)
            _render_sources(retrieved_sources)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_answer,
                "sources": retrieved_sources,
            }
        )


def main() -> None:
    cfg = RAGConfig.from_env()
    _init_session_state()

    (
        api_key,
        llm_api_key,
        provider,
        model_choice,
        top_k,
        temperature,
        chunk_size,
        chunk_overlap,
        store,
    ) = _render_sidebar(cfg)

    header = st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    )
    with header:
        with st.container(gap=None):
            st.title("RAG Quest", icon=":material/manage_search:")
            st.caption("Grounded Q&A over your documents with Gemini & ChromaDB")

        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            kb_chunks = store.count() if store is not None else 0
            kb_badge = f":green-badge[{kb_chunks} chunks]" if kb_chunks > 0 else ":orange-badge[Empty KB]"
            st.markdown(f":blue-badge[{model_choice}] {kb_badge}")

            view_choice = st.segmented_control(
                "Workspace view",
                options=["Chat", "Knowledge base"],
                key="active_view",
                selection_mode="single",
                required=True,
                label_visibility="collapsed",
                format_func=lambda v: f":material/chat: {v}" if v == "Chat" else f":material/database: {v}",
            )

            if view_choice == "Chat" and st.session_state.messages:
                if st.button(
                    "Clear chat",
                    icon=":material/delete_sweep:",
                    type="tertiary",
                    help="Clear conversation history",
                ):
                    st.session_state.messages = []
                    st.rerun()

    st.space("small")

    if st.session_state.active_view == "Knowledge base":
        _render_knowledge_base_view(cfg, api_key, store, chunk_size, chunk_overlap)
    else:
        _render_chat_view(
            cfg=cfg,
            api_key=api_key,
            llm_api_key=llm_api_key,
            provider=provider,
            model_choice=model_choice,
            top_k=top_k,
            temperature=temperature,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            store=store,
        )


if __name__ == "__main__":
    main()

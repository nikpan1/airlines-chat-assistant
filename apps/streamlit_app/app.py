from __future__ import annotations

import sys
import importlib
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

st = importlib.import_module("streamlit")

Settings = importlib.import_module("airline_chatbot.config").Settings
providers_factory = importlib.import_module("airline_chatbot.providers.factory")
ChromaIndexer = importlib.import_module("airline_chatbot.rag.indexer").ChromaIndexer
RagPipeline = importlib.import_module("airline_chatbot.rag.pipeline").RagPipeline
ChromaRetriever = importlib.import_module(
    "airline_chatbot.rag.retriever"
).ChromaRetriever
ChatService = importlib.import_module(
    "airline_chatbot.services.chat_service"
).ChatService
create_embedding_provider = providers_factory.create_embedding_provider
create_llm_provider = providers_factory.create_llm_provider


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return

    with st.expander(f"Cytowania ({len(citations)})"):
        for index, citation in enumerate(citations, start=1):
            source = citation.get("source", "unknown")
            score = citation.get("score", "-")
            excerpt = citation.get("excerpt", "")
            st.markdown(f"{index}. **{source}** | score: `{score}`")
            if excerpt:
                st.caption(excerpt)


@st.cache_resource(show_spinner=False)
def _create_chat_service() -> Any:
    settings = Settings.from_env()
    llm_provider = create_llm_provider(settings)
    embedding_provider = create_embedding_provider(settings)

    indexer = ChromaIndexer(settings=settings, embedding_provider=embedding_provider)
    indexer.ensure_index()

    retriever = ChromaRetriever(
        settings=settings, embedding_provider=embedding_provider
    )
    pipeline = RagPipeline(
        settings=settings, llm_provider=llm_provider, retriever=retriever
    )
    return ChatService(pipeline)


def main() -> None:
    st.set_page_config(page_title="Airline Chat Assistant", page_icon="✈️")
    st.title("Airline Chat Assistant")
    st.caption("RAG MVP: odpowiedzi na podstawie regulaminów najpopularniejszych linii lotniczych w Polsce")

    try:
        chat_service = _create_chat_service()
    except Exception as exc:
        st.error(f"Nie udalo sie uruchomic aplikacji: {exc}")
        st.stop()
        return

    messages = st.session_state.setdefault("messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_citations(message.get("citations", []))

    question = st.chat_input("Zadaj pytanie o regulamin jakiejś linii lotniczej")
    if not question:
        return

    user_message = {"role": "user", "content": question}
    messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Szukam odpowiedzi w regulaminie..."):
            response = chat_service.ask(question=question, chat_history=messages)
        st.markdown(response["content"])
        _render_citations(response.get("citations", []))

    messages.append(response)


if __name__ == "__main__":
    main()

from __future__ import annotations

from typing import Any

import streamlit as st

from airline_chatbot.config import Settings
from airline_chatbot.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from airline_chatbot.rag.indexer import ChromaIndexer
from airline_chatbot.rag.pipeline import RagPipeline
from airline_chatbot.rag.retriever import ChromaRetriever
from airline_chatbot.services.chat_service import ChatService


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return

    with st.expander(f"Cytowania ({len(citations)})"):
        for index, citation in enumerate(citations, start=1):
            source = citation.get("source", "unknown")
            source_url = str(citation.get("source_url", "")).strip()
            score = citation.get("score", "-")
            excerpt = citation.get("excerpt", "")
            st.markdown(f"{index}. **{source}** | score: `{score}`")
            if source_url:
                st.markdown(f"Oryginalne zrodlo: [{source_url}]({source_url})")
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
    st.caption(
        "RAG MVP: odpowiedzi na podstawie regulaminów najpopularniejszych linii lotniczych w Polsce"
    )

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

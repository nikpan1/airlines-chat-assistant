from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from airline_chatbot.config import Settings
from airline_chatbot.domain.models import RetrievedChunk
from airline_chatbot.rag.pipeline import (
    FALLBACK_ANSWER,
    GENERIC_AIRLINE_FALLBACK_PREFIX,
    RagPipeline,
)


class FakeLLMProvider:
    def __init__(self, answer: str = "To jest odpowiedz") -> None:
        self.answer = answer
        self.last_system_prompt: str | None = None
        self.last_user_prompt: str | None = None

    def generate_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.answer


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.last_query: str | None = None
        self.last_airline_name: str | None = None
        self.last_top_k: int | None = None

    def retrieve(
        self,
        query: str,
        *,
        airline_name: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        self.last_query = query
        self.last_airline_name = airline_name
        self.last_top_k = top_k
        return list(self._chunks)


def _make_settings() -> Settings:
    return Settings(
        openai_api_key="test-key",
        llm_provider="openai",
        top_k=4,
        top_k_retrieval=12,
        top_k_context=2,
        score_threshold=0.35,
    )


def test_pipeline_routes_by_airline_and_adds_header() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="# Ciaza\nRyanair pozwala latac do 28 tygodnia.",
                score=0.91,
                metadata={
                    "airline_name": "Ryanair",
                    "source_file": "data/processed/ryanair/rules.md",
                    "source_url": "https://example.com/ryanair/rules",
                    "document_id": "ryanair-rules",
                },
            ),
            RetrievedChunk(
                text="# Ciaza\nWymagane zaswiadczenie po 28 tygodniu.",
                score=0.82,
                metadata={
                    "airline_name": "Ryanair",
                    "source_file": "data/processed/ryanair/rules.md",
                    "source_url": "https://example.com/ryanair/rules",
                    "document_id": "ryanair-rules",
                },
            ),
        ]
    )
    llm = FakeLLMProvider(answer="Przewoz jest mozliwy pod warunkami.")
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Jak Ryanair podchodzi do kobiet w ciazy?")

    assert retriever.last_airline_name == "Ryanair"
    assert retriever.last_top_k == 12
    assert answer.answer.startswith("Dotyczy linii: Ryanair")
    assert answer.used_chunks_count == 2
    assert len(answer.citations) == 1
    assert answer.citations[0]["source"] == "data/processed/ryanair/rules.md"
    assert answer.citations[0]["source_url"] == "https://example.com/ryanair/rules"
    assert answer.citations[0]["section"] == "Ciaza"


def test_pipeline_inherits_airline_from_history_for_follow_up() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="# Ciaza\nRyanair ma oddzielny zapis dla ciezarnych.",
                score=0.88,
                metadata={
                    "airline_name": "Ryanair",
                    "source_file": "data/processed/ryanair/rules.md",
                    "source_url": "https://example.com/ryanair/rules",
                    "document_id": "ryanair-rules",
                },
            )
        ]
    )
    llm = FakeLLMProvider()
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    history: Sequence[Mapping[str, Any]] = [
        {
            "role": "user",
            "content": "Jak wyglada polityka Ryanair jak chodzi o kobiety w ciazy?",
        },
        {
            "role": "assistant",
            "content": "Dotyczy linii: Ryanair\n\nTo zalezy od tygodnia ciazy.",
        },
    ]

    pipeline.run("kobiety w ciazy", chat_history=history)

    assert retriever.last_airline_name == "Ryanair"
    assert retriever.last_query is not None
    assert "Dopytanie: kobiety w ciazy" in retriever.last_query
    assert "linia lotnicza: Ryanair" in retriever.last_query


def test_pipeline_returns_fallback_when_no_valid_chunks_for_active_airline() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="Brak istotnych danych",
                score=0.1,
                metadata={
                    "airline_name": "Lufthansa",
                    "source_file": "data/processed/lufthansa/rules.md",
                    "source_url": "https://example.com/lufthansa/rules",
                    "document_id": "lufthansa-rules",
                },
            )
        ]
    )
    llm = FakeLLMProvider(answer="To nie powinno zostac uzyte")
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Co mowi Lufthansa o bagazu podrecznym?")

    assert retriever.last_airline_name == "Lufthansa"
    assert answer.answer == FALLBACK_ANSWER
    assert answer.citations == []
    assert answer.used_chunks_count == 0


def test_pipeline_uses_top_airline_chunks_when_scores_are_low() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="# Regulacje\nRyanair posiada ogolne warunki przewozu.",
                score=0.12,
                metadata={
                    "airline_name": "Ryanair",
                    "source_file": "data/processed/ryanair/rules.md",
                    "source_url": "https://example.com/ryanair/rules",
                    "document_id": "ryanair-rules",
                },
            )
        ]
    )
    llm = FakeLLMProvider(answer="Ryanair publikuje regulacje przewozu.")
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Ryanair powiedz cos o ich regulacjach")

    assert answer.answer.startswith("Dotyczy linii: Ryanair")
    assert answer.used_chunks_count == 1


def test_pipeline_uses_global_mode_without_active_airline() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="# Bagaz\nWaga bagazu zalezy od taryfy.",
                score=0.9,
                metadata={
                    "airline_name": "Ryanair",
                    "source_file": "data/processed/ryanair/rules.md",
                    "source_url": "https://example.com/ryanair/rules",
                    "document_id": "ryanair-rules",
                },
            )
        ]
    )
    llm = FakeLLMProvider(answer="To zależy od przewoźnika i taryfy.")
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Jaki jest limit bagazu?")

    assert retriever.last_airline_name is None
    assert answer.answer.startswith(GENERIC_AIRLINE_FALLBACK_PREFIX)


def test_pipeline_uses_top_global_chunks_when_query_is_broad_and_scores_are_low() -> (
    None
):
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="# Odprawa\nZasady odprawy zaleza od taryfy i lotniska.",
                score=0.09,
                metadata={
                    "airline_name": "Wizz Air",
                    "source_file": "data/processed/wizzair/checkin.md",
                    "source_url": "https://example.com/wizz/checkin",
                    "document_id": "wizz-checkin",
                },
            )
        ]
    )
    llm = FakeLLMProvider(answer="Odprawa moze byc online lub lotniskowa.")
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Jak wygladaja odprawy?")

    assert retriever.last_airline_name is None
    assert answer.answer.startswith(GENERIC_AIRLINE_FALLBACK_PREFIX)
    assert answer.answer != FALLBACK_ANSWER


def test_pipeline_strips_hallucinated_airline_header_in_global_mode() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text="# Odprawa\nSzczegoly zaleza od wybranej taryfy.",
                score=0.9,
                metadata={
                    "airline_name": "Wizz Air",
                    "source_file": "data/processed/wizzair/checkin.md",
                    "source_url": "https://example.com/wizz/checkin",
                    "document_id": "wizz-checkin",
                },
            )
        ]
    )
    llm = FakeLLMProvider(
        answer=(
            "Dotyczy linii: Wizz Air\n\n"
            "Odprawy online i lotniskowe moga roznic sie miedzy przewoznikami."
        )
    )
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Jak wygladaja odprawy?")

    assert answer.answer.startswith(GENERIC_AIRLINE_FALLBACK_PREFIX)
    assert "Dotyczy linii:" not in answer.answer


def test_pipeline_citation_excerpt_is_sentence_and_without_html() -> None:
    retriever = FakeRetriever(
        chunks=[
            RetrievedChunk(
                text=(
                    "# Bagaz\n"
                    "<p>Pasazer moze zabrac jedna sztuke bagazu podrecznego.</p>\n"
                    "<strong>Waga maksymalna to 8 kg.</strong>"
                ),
                score=0.9,
                metadata={
                    "airline_name": "LOT",
                    "source_file": "data/processed/lot/rules.md",
                    "source_url": "https://example.com/lot/rules",
                    "document_id": "lot-rules",
                },
            )
        ]
    )
    llm = FakeLLMProvider(answer="LOT opisuje limity bagazu podrecznego.")
    pipeline = RagPipeline(
        settings=_make_settings(), llm_provider=llm, retriever=retriever
    )

    answer = pipeline.run("Co mowi LOT o bagazu podrecznym?")

    assert answer.citations
    excerpt = str(answer.citations[0]["excerpt"])
    assert "<" not in excerpt
    assert ">" not in excerpt
    assert excerpt.endswith(".")

from __future__ import annotations

import unicodedata
from pathlib import Path

from airline_chatbot.config import Settings
from airline_chatbot.domain.models import ChatAnswer, RetrievedChunk
from airline_chatbot.providers.base import LLMProvider
from airline_chatbot.rag.retriever import ChromaRetriever

FALLBACK_ANSWER = "Nie znalazłem takiej informacji w dostępnych regulaminach"


class RagPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        llm_provider: LLMProvider,
        retriever: ChromaRetriever,
        system_prompt_path: str = "src/airline_chatbot/prompts/system_prompt.txt",
    ) -> None:
        self._settings = settings
        self._llm_provider = llm_provider
        self._retriever = retriever
        self._system_prompt_path = Path(system_prompt_path)

    def run(self, question: str) -> ChatAnswer:
        normalized_question = question.strip()
        if not normalized_question:
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        retrieved_chunks = self._retriever.retrieve(normalized_question)
        valid_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk.score >= self._settings.score_threshold
        ]
        if not valid_chunks:
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        answer = self._llm_provider.generate_answer(
            system_prompt=self._load_system_prompt(),
            user_prompt=_build_user_prompt(normalized_question, valid_chunks),
            temperature=0.0,
        )

        if _is_fallback_answer(answer):
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        citations = [_chunk_to_citation(chunk) for chunk in valid_chunks]
        return ChatAnswer(
            answer=answer,
            citations=citations,
            used_chunks_count=len(valid_chunks),
        )

    def _load_system_prompt(self) -> str:
        if self._system_prompt_path.exists():
            content = self._system_prompt_path.read_text(encoding="utf-8").strip()
            if content:
                return content

        return (
            "Jestes asystentem linii lotniczych. Odpowiadaj tylko na podstawie podanego "
            "kontekstu. Jesli brak informacji w kontekscie, odpowiedz dokladnie: "
            f"'{FALLBACK_ANSWER}'."
        )


def _build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context_parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        source = str(chunk.metadata.get("source_file", "unknown"))
        context_parts.append(f"[{index}] source={source}\n{chunk.text}")

    context = "\n\n".join(context_parts)
    return (
        "Kontekst regulaminu:\n"
        f"{context}\n\n"
        "Pytanie uzytkownika:\n"
        f"{question}\n\n"
        "Odpowiedz po polsku i trzymaj sie faktow z kontekstu."
    )


def _chunk_to_citation(chunk: RetrievedChunk) -> dict[str, str | float]:
    excerpt = chunk.text.replace("\n", " ").strip()
    if len(excerpt) > 220:
        excerpt = f"{excerpt[:220].rstrip()}..."

    return {
        "source": str(chunk.metadata.get("source_file", "unknown")),
        "excerpt": excerpt,
        "score": round(chunk.score, 4),
    }


def _is_fallback_answer(answer: str) -> bool:
    normalized_answer = _normalize_text(answer)
    normalized_fallback = _normalize_text(FALLBACK_ANSWER)
    if normalized_answer == normalized_fallback:
        return True

    return (
        "nie znalaz" in normalized_answer
        and "informacji" in normalized_answer
        and "regulamin" in normalized_answer
    )


def _normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(without_marks.lower().split())

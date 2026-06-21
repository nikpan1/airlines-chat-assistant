from __future__ import annotations

import logging
import re
import unicodedata
from html import unescape
from collections.abc import Mapping, Sequence
from pathlib import Path

from airline_chatbot.config import Settings
from airline_chatbot.domain.models import ChatAnswer, RetrievedChunk
from airline_chatbot.providers.base import LLMProvider
from airline_chatbot.rag.retriever import ChromaRetriever

FALLBACK_ANSWER = "Nie znalazłem takiej informacji w dostępnych regulaminach"
GENERIC_AIRLINE_FALLBACK_PREFIX = (
    "Nie widzę, do jakiej linii lotniczej się odnosisz, więc podaję ogólne zasady."
)

_LOGGER = logging.getLogger(__name__)

_AIRLINE_ALIASES: dict[str, tuple[str, ...]] = {
    "Ryanair": ("ryanair",),
    "Wizz Air": ("wizz air", "wizzair", "wizz"),
    "LOT": ("lot", "pll lot", "polskie linie lotnicze lot"),
    "Lufthansa": ("lufthansa",),
    "Enter Air": ("enter air", "enterair"),
    "KLM Royal Dutch Airlines": ("klm", "klm royal dutch airlines"),
}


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

    def run(
        self,
        question: str,
        *,
        chat_history: Sequence[Mapping[str, str]] | None = None,
    ) -> ChatAnswer:
        normalized_question = question.strip()
        if not normalized_question:
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        normalized_history = _normalize_chat_history(chat_history)
        active_airline = _resolve_active_airline(
            normalized_question, normalized_history
        )
        rewritten_query = _rewrite_query(
            normalized_question,
            [],
            active_airline,
        )

        _LOGGER.info(
            "RAG routing: airline=%s rewritten_query=%r",
            active_airline or "GLOBAL",
            rewritten_query,
        )

        retrieved_chunks = self._retriever.retrieve(
            rewritten_query,
            airline_name=active_airline,
            top_k=self._settings.top_k_retrieval,
        )
        score_threshold = _effective_score_threshold(
            default_threshold=self._settings.score_threshold,
            active_airline=active_airline,
        )
        valid_chunks = [
            chunk for chunk in retrieved_chunks if chunk.score >= score_threshold
        ]
        _LOGGER.info("RAG retrieval: candidates_after_threshold=%s", len(valid_chunks))

        if (
            not valid_chunks
            and retrieved_chunks
            and _is_broad_airline_question(rewritten_query)
        ):
            _LOGGER.info(
                "RAG retrieval: using fallback-to-top chunks mode=%s",
                "AIRLINE" if active_airline else "GLOBAL",
            )
            valid_chunks = list(retrieved_chunks[: self._settings.top_k_context])

        if not valid_chunks:
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        reranked_chunks = _rerank_chunks(rewritten_query, valid_chunks, active_airline)
        context_chunks = reranked_chunks[: self._settings.top_k_context]
        if not context_chunks:
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        answer = self._llm_provider.generate_answer(
            system_prompt=self._build_system_prompt(active_airline),
            user_prompt=_build_user_prompt(
                rewritten_query,
                context_chunks,
                active_airline=active_airline,
            ),
            temperature=0.0,
        )

        if _is_fallback_answer(answer):
            return ChatAnswer(answer=FALLBACK_ANSWER, citations=[], used_chunks_count=0)

        final_answer = _attach_airline_header(answer, active_airline)
        citations = _build_citations(context_chunks)
        _LOGGER.info(
            "RAG retrieval: citation_sources=%s",
            [citation["source"] for citation in citations],
        )

        return ChatAnswer(
            answer=final_answer,
            citations=citations,
            used_chunks_count=len(context_chunks),
        )

    def _build_system_prompt(self, active_airline: str | None) -> str:
        base_prompt = self._load_system_prompt()
        if not active_airline:
            return base_prompt

        return (
            f"{base_prompt}\n"
            f"Aktywna linia lotnicza: {active_airline}.\n"
            "Mozesz uzywac tylko faktow z kontekstu tej linii.\n"
            "Nie wolno pozyczac informacji z dokumentow innych linii.\n"
            "Jesli brakuje danych dla aktywnej linii, zwroc dokladnie fallback."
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


def _build_user_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    active_airline: str | None,
) -> str:
    context_parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        source = str(chunk.metadata.get("source_file", "unknown"))
        airline_name = str(chunk.metadata.get("airline_name", "unknown"))
        context_parts.append(
            f"[{index}] source={source} airline={airline_name}\n{chunk.text}"
        )

    context = "\n\n".join(context_parts)
    airline_line = (
        f"Aktywna linia: {active_airline}\n"
        if active_airline
        else "Aktywna linia: brak\n"
    )
    return (
        "Kontekst regulaminu:\n"
        f"{context}\n\n"
        f"{airline_line}"
        "Pytanie uzytkownika:\n"
        f"{question}\n\n"
        "Odpowiedz po polsku i trzymaj sie faktow z kontekstu."
    )


def _build_citations(chunks: Sequence[RetrievedChunk]) -> list[dict[str, str | float]]:
    citations: list[dict[str, str | float]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for chunk in chunks:
        source = str(chunk.metadata.get("source_file", "unknown"))
        document_id = str(chunk.metadata.get("document_id", source))
        section = _extract_section_name(chunk.text)
        key = (source, document_id, section)
        if key in seen_keys:
            continue

        seen_keys.add(key)
        citations.append(_chunk_to_citation(chunk, section=section))

    return citations


def _chunk_to_citation(
    chunk: RetrievedChunk,
    *,
    section: str,
) -> dict[str, str | float]:
    excerpt = _build_citation_excerpt(chunk.text)

    citation: dict[str, str | float] = {
        "source": str(chunk.metadata.get("source_file", "unknown")),
        "source_url": str(chunk.metadata.get("source_url", "")),
        "excerpt": excerpt,
        "score": round(chunk.score, 4),
    }
    if section:
        citation["section"] = section
    return citation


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


def _resolve_active_airline(
    question: str,
    chat_history: Sequence[Mapping[str, str]],
) -> str | None:
    from_question = _detect_airline_name(question)
    if from_question:
        return from_question

    for entry in reversed(chat_history):
        role = str(entry.get("role", "")).strip().lower()
        if role not in {"user", "assistant"}:
            continue

        from_history = _detect_airline_name(str(entry.get("content", "")))
        if from_history:
            return from_history

    return None


def _detect_airline_name(text: str) -> str | None:
    if not text.strip():
        return None

    normalized_text = _normalize_text(text)
    alias_to_canonical: list[tuple[str, str]] = []
    for canonical, aliases in _AIRLINE_ALIASES.items():
        for alias in aliases:
            alias_to_canonical.append((alias, canonical))

    alias_to_canonical.sort(key=lambda item: len(item[0]), reverse=True)
    for alias, canonical in alias_to_canonical:
        pattern = rf"\b{re.escape(alias)}\b"
        if re.search(pattern, normalized_text):
            return canonical

    return None


def _rewrite_query(
    question: str,
    chat_history: Sequence[Mapping[str, str]],
    active_airline: str | None,
) -> str:
    normalized_question = question.strip()
    previous_topic = _last_user_topic(chat_history, question=normalized_question)
    rewritten = normalized_question

    if previous_topic and _looks_like_follow_up(normalized_question):
        rewritten = f"{previous_topic}. Dopytanie: {normalized_question}"

    if active_airline and not _detect_airline_name(normalized_question):
        rewritten = f"{rewritten} (linia lotnicza: {active_airline})"

    rewritten = _apply_query_expansion(rewritten)

    return rewritten


def _last_user_topic(
    chat_history: Sequence[Mapping[str, str]], *, question: str
) -> str | None:
    for entry in reversed(chat_history):
        role = str(entry.get("role", "")).strip().lower()
        content = str(entry.get("content", "")).strip()
        if role != "user" or not content:
            continue
        if _normalize_text(content) == _normalize_text(question):
            continue
        return content

    return None


def _looks_like_follow_up(question: str) -> bool:
    normalized = question.strip().lower()
    if not normalized:
        return False

    tokens = _tokenize(normalized)
    if len(tokens) <= 6:
        return True

    follow_up_starts = (
        "a ",
        "a co",
        "co z",
        "a jak",
        "a czy",
        "a jesli",
        "i ",
        "oraz ",
    )
    return any(normalized.startswith(prefix) for prefix in follow_up_starts)


def _rerank_chunks(
    query: str,
    chunks: Sequence[RetrievedChunk],
    active_airline: str | None,
) -> list[RetrievedChunk]:
    query_tokens = _tokenize(query)
    active_airline_normalized = _normalize_text(active_airline or "")

    scored_chunks: list[tuple[float, RetrievedChunk]] = []
    for chunk in chunks:
        chunk_tokens = _tokenize(chunk.text)
        overlap_score = _fuzzy_overlap_ratio(query_tokens, chunk_tokens)

        rerank_score = chunk.score + (0.25 * overlap_score)
        chunk_airline = _normalize_text(str(chunk.metadata.get("airline_name", "")))
        if active_airline_normalized and chunk_airline == active_airline_normalized:
            rerank_score += 0.15

        scored_chunks.append((rerank_score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored_chunks]


def _attach_airline_header(answer: str, active_airline: str | None) -> str:
    if not active_airline:
        cleaned_answer = _strip_leading_airline_header(answer)
        normalized_answer = _normalize_text(cleaned_answer)
        normalized_prefix = _normalize_text(GENERIC_AIRLINE_FALLBACK_PREFIX)
        if normalized_prefix in normalized_answer:
            return cleaned_answer
        return f"{GENERIC_AIRLINE_FALLBACK_PREFIX}\n\n{cleaned_answer}"

    expected_header = f"Dotyczy linii: {active_airline}"
    normalized_answer = _normalize_text(answer)
    if _normalize_text(expected_header) in normalized_answer:
        return answer
    return f"{expected_header}\n\n{answer}"


def _strip_leading_airline_header(answer: str) -> str:
    stripped = re.sub(r"^\s*Dotyczy linii:\s*[^\n]+\n+\s*", "", answer)
    return stripped.strip()


def _normalize_chat_history(
    chat_history: Sequence[Mapping[str, str]] | None,
) -> list[dict[str, str]]:
    if not chat_history:
        return []

    normalized: list[dict[str, str]] = []
    for entry in chat_history:
        role = str(entry.get("role", "")).strip().lower()
        content = str(entry.get("content", "")).strip()
        if role and content:
            normalized.append({"role": role, "content": content})

    return normalized


def _extract_section_name(chunk_text: str) -> str:
    for line in chunk_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return ""


def _build_citation_excerpt(chunk_text: str, *, max_chars: int = 280) -> str:
    text = _sanitize_citation_text(chunk_text)
    if not text:
        return ""

    sentences = [
        item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()
    ]
    if not sentences:
        return _truncate_without_cutting_word(text, max_chars=max_chars)

    excerpt_parts: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*excerpt_parts, sentence])
        if len(candidate) <= max_chars:
            excerpt_parts.append(sentence)
            continue
        break

    if excerpt_parts:
        return " ".join(excerpt_parts)

    return _truncate_without_cutting_word(text, max_chars=max_chars)


def _sanitize_citation_text(chunk_text: str) -> str:
    lines: list[str] = []
    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^[-*]\s+", "", line)
        lines.append(line)

    base_text = " ".join(lines) if lines else chunk_text
    without_html = re.sub(r"<[^>]+>", " ", base_text)
    without_links = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", without_html)
    normalized = unescape(without_links)
    return " ".join(normalized.split())


def _truncate_without_cutting_word(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars].rstrip()
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space].rstrip()
    return f"{truncated}..."


def _normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(without_marks.lower().split())


def _tokenize(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", _normalize_text(value))


def _fuzzy_overlap_ratio(
    query_tokens: Sequence[str], chunk_tokens: Sequence[str]
) -> float:
    if not query_tokens or not chunk_tokens:
        return 0.0

    unique_chunk_tokens = list(dict.fromkeys(chunk_tokens))
    matched = 0
    for query_token in query_tokens:
        if _matches_any_token(query_token, unique_chunk_tokens):
            matched += 1

    return matched / len(query_tokens)


def _matches_any_token(query_token: str, chunk_tokens: Sequence[str]) -> bool:
    if not query_token:
        return False

    for chunk_token in chunk_tokens:
        if query_token == chunk_token:
            return True
        if len(query_token) >= 5 and len(chunk_token) >= 4:
            if query_token.startswith(chunk_token) or chunk_token.startswith(
                query_token
            ):
                return True
        if len(query_token) >= 6 and len(chunk_token) >= 6:
            if query_token[:5] == chunk_token[:5]:
                return True

    return False


def _effective_score_threshold(
    *, default_threshold: float, active_airline: str | None
) -> float:
    if not active_airline:
        return default_threshold
    return min(default_threshold, 0.2)


def _is_broad_airline_question(query: str) -> bool:
    normalized = _normalize_text(query)
    broad_markers = (
        "regulac",
        "regulamin",
        "warunk",
        "zasad",
        "przepi",
        "powiedz cos",
        "powiedz cos o",
        "ogoln",
    )
    return any(marker in normalized for marker in broad_markers)


def _apply_query_expansion(query: str) -> str:
    normalized = _normalize_text(query)

    if _is_pregnancy_query(normalized):
        return (
            f"{query} "
            "temat: ciaza, zdolnosc do lotu, zaswiadczenie lekarskie, medif, tydzien ciazy"
        )

    return query


def _is_pregnancy_query(normalized_query: str) -> bool:
    markers = ("ciaz", "kobiet", "pregnan", "medif", "w ciazy")
    return any(marker in normalized_query for marker in markers)

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from airline_chatbot.rag.pipeline import RagPipeline


class ChatService:
    def __init__(self, pipeline: RagPipeline) -> None:
        self._pipeline = pipeline

    def ask(
        self,
        question: str,
        chat_history: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        normalized_chat_history = _normalize_chat_history(chat_history)

        result = self._pipeline.run(question, chat_history=normalized_chat_history)
        return {
            "role": "assistant",
            "content": result.answer,
            "citations": result.citations,
            "used_chunks_count": result.used_chunks_count,
        }


def _normalize_chat_history(
    chat_history: Sequence[Mapping[str, Any]] | None,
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

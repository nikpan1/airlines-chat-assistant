from __future__ import annotations

from pathlib import Path

from airline_chatbot.domain.models import DocumentChunk


def chunk_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str,
    airline: str = "Ryanair",
) -> list[DocumentChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    normalized_text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not normalized_text:
        return []

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap
    source_name = Path(source_file).name

    for chunk_index, start in enumerate(range(0, len(normalized_text), step)):
        end = start + chunk_size
        chunk_body = normalized_text[start:end].strip()
        if not chunk_body:
            continue

        chunk_id = f"{source_name}:{chunk_index}"
        chunks.append(
            DocumentChunk(
                id=chunk_id,
                text=chunk_body,
                metadata={
                    "source_file": source_file,
                    "airline": airline,
                    "chunk_index": chunk_index,
                },
            ),
        )

        if end >= len(normalized_text):
            break

    return chunks

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from airline_chatbot.domain.models import DocumentChunk


def chunk_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str,
    airline_name: str = "Ryanair",
    source_url: str = "",
    last_updated: str = "",
    doc_hash: str = "",
    document_id: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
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
    normalized_extra_metadata = extra_metadata.copy() if extra_metadata else {}
    sections = _split_markdown_into_sections(normalized_text)
    global_chunk_index = 0

    for section in sections:
        section_text = section.strip()
        if not section_text:
            continue

        for start in range(0, len(section_text), step):
            end = start + chunk_size
            chunk_body = section_text[start:end].strip()
            if not chunk_body:
                continue

            doc_identifier = document_id or source_name
            chunk_id = f"{doc_identifier}:{global_chunk_index}"
            chunk_metadata = {
                "source_file": source_file,
                "airline_name": airline_name,
                "airline": airline_name,
                "source_url": source_url,
                "last_updated": last_updated,
                "chunk_index": global_chunk_index,
                "doc_hash": doc_hash,
                "document_id": doc_identifier,
            }
            chunk_metadata.update(normalized_extra_metadata)

            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    text=chunk_body,
                    metadata=chunk_metadata,
                ),
            )
            global_chunk_index += 1

            if end >= len(section_text):
                break

    return chunks


def _split_markdown_into_sections(markdown_text: str) -> list[str]:
    heading_pattern = re.compile(r"(?m)^#{1,6}\s+.+$")
    matches = list(heading_pattern.finditer(markdown_text))
    if not matches:
        return [markdown_text]

    sections: list[str] = []
    first_heading_start = matches[0].start()
    intro = markdown_text[:first_heading_start].strip()
    if intro:
        sections.append(intro)

    for index, heading in enumerate(matches):
        start = heading.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(markdown_text)
        )
        section = markdown_text[start:end].strip()
        if section:
            sections.append(section)

    return sections

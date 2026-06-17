from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceConfig:
    id: str
    airline_name: str
    source_url: str
    source_type: str
    language: str = "pl"
    enabled: bool = True
    notes: str | None = None


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    airline_name: str
    source_url: str
    source_title: str
    raw_text: str
    clean_markdown: str
    last_updated: str | None
    fetched_at: str
    doc_hash: str
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "airline_name": self.airline_name,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "raw_text": self.raw_text,
            "clean_markdown": self.clean_markdown,
            "last_updated": self.last_updated,
            "fetched_at": self.fetched_at,
            "doc_hash": self.doc_hash,
            "extra_metadata": self.extra_metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SourceDocument":
        return cls(
            document_id=str(payload["document_id"]),
            airline_name=str(payload["airline_name"]),
            source_url=str(payload["source_url"]),
            source_title=str(payload.get("source_title", "")),
            raw_text=str(payload.get("raw_text", "")),
            clean_markdown=str(payload.get("clean_markdown", "")),
            last_updated=_as_optional_str(payload.get("last_updated")),
            fetched_at=str(payload.get("fetched_at", "")),
            doc_hash=str(payload.get("doc_hash", "")),
            extra_metadata=_as_metadata(payload.get("extra_metadata")),
        )


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    value_str = str(value).strip()
    if not value_str:
        return None
    return value_str


def _as_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}

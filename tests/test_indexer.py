from __future__ import annotations

import json
from pathlib import Path

from airline_chatbot.config import Settings
from airline_chatbot.rag import indexer as indexer_module
from airline_chatbot.rag.indexer import ChromaIndexer


class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


class FakeCollection:
    def __init__(self) -> None:
        self.deleted_ids: list[list[str]] = []
        self.upsert_calls: list[dict[str, object]] = []

    def get(self, include: list[str]) -> dict[str, object]:
        assert include == ["metadatas"]
        return {
            "ids": ["lot_terms:0", "deleted_doc:0"],
            "metadatas": [
                {"document_id": "lot_terms", "doc_hash": "hash-1"},
                {"document_id": "deleted_doc", "doc_hash": "stale-hash"},
            ],
        }

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, object]],
        embeddings: list[list[float]],
    ) -> None:
        self.upsert_calls.append(
            {
                "ids": ids,
                "documents": documents,
                "metadatas": metadatas,
                "embeddings": embeddings,
            },
        )

    def delete(self, ids: list[str]) -> None:
        self.deleted_ids.append(ids)


class FakeClient:
    def __init__(self) -> None:
        self.collection = FakeCollection()

    def get_or_create_collection(self, name: str) -> FakeCollection:
        assert name == "airline_rules"
        return self.collection

    def get_collection(self, name: str) -> FakeCollection:
        assert name == "airline_rules"
        return self.collection


def test_indexer_incremental_upserts_only_changed_docs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    processed_dir = tmp_path / "processed"
    airline_dir = processed_dir / "lot"
    airline_dir.mkdir(parents=True)
    _write_doc(processed_dir / "clean_report.json", {"stage": "clean", "sources": []})

    _write_doc(
        airline_dir / "lot_terms.json",
        {
            "document_id": "lot_terms",
            "airline_name": "LOT",
            "source_url": "https://example.com/lot",
            "source_title": "LOT Terms",
            "raw_text": "abc",
            "clean_markdown": "# LOT\n\nReguly lotu",
            "last_updated": "2026-01-01",
            "fetched_at": "2026-01-02T00:00:00+00:00",
            "doc_hash": "hash-1",
            "extra_metadata": {"source_file": "data/processed/lot/lot_terms.md"},
        },
    )
    _write_doc(
        airline_dir / "lot_baggage.json",
        {
            "document_id": "lot_baggage",
            "airline_name": "LOT",
            "source_url": "https://example.com/lot-baggage",
            "source_title": "LOT Baggage",
            "raw_text": "def",
            "clean_markdown": "# Bagaz\n\nDozwolony limit bagazu.",
            "last_updated": "2026-01-01",
            "fetched_at": "2026-01-02T00:00:00+00:00",
            "doc_hash": "hash-2",
            "extra_metadata": {"source_file": "data/processed/lot/lot_baggage.md"},
        },
    )

    fake_client = FakeClient()
    monkeypatch.setattr(indexer_module, "_create_chroma_client", lambda _: fake_client)

    settings = Settings(
        openai_api_key="test-key",
        llm_provider="openai",
        processed_data_dir=str(processed_dir),
    )
    indexer = ChromaIndexer(
        settings=settings, embedding_provider=FakeEmbeddingProvider()
    )

    summary = indexer.ensure_index()

    assert summary["upserted_documents"] == 1
    assert summary["deleted_documents"] == 1
    assert summary["upserted_chunks"] >= 1
    assert fake_client.collection.deleted_ids
    assert fake_client.collection.upsert_calls

    metadata = fake_client.collection.upsert_calls[0]["metadatas"][0]
    assert metadata["airline_name"] == "LOT"
    assert metadata["source_url"] == "https://example.com/lot-baggage"
    assert metadata["doc_hash"] == "hash-2"


def _write_doc(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

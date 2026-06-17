from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

from airline_chatbot.config import Settings
from airline_chatbot.ingestion.models import SourceDocument
from airline_chatbot.providers.base import EmbeddingProvider, ProviderError
from airline_chatbot.rag.chunking import chunk_text


class ChromaIndexer:
    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        source_path: str = "data/example-ryanir.txt",
    ) -> None:
        self._settings = settings
        self._embedding_provider = embedding_provider
        self._legacy_source_path = Path(source_path)
        self._processed_data_dir = Path(settings.processed_data_dir)
        self._client = _create_chroma_client(settings.chroma_persist_dir)

    def ensure_index(
        self, *, airline_name: str | None = None, dry_run: bool = False
    ) -> dict[str, int]:
        documents = self._load_processed_documents(airline_name=airline_name)
        if not documents:
            legacy_document = self._load_legacy_document(airline_name=airline_name)
            documents = [legacy_document] if legacy_document else []
        if not documents:
            return {
                "upserted_documents": 0,
                "deleted_documents": 0,
                "upserted_chunks": 0,
            }

        document_by_id = {item.document_id: item for item in documents}
        collection = self._get_collection(create=True)
        current_state = self._read_collection_state(collection)

        deleted_document_ids = sorted(
            set(current_state.keys()) - set(document_by_id.keys())
        )
        changed_document_ids = [
            doc_id
            for doc_id, document in document_by_id.items()
            if doc_id not in current_state
            or current_state[doc_id]["doc_hash"] != document.doc_hash
        ]

        if dry_run:
            return {
                "upserted_documents": len(changed_document_ids),
                "deleted_documents": len(deleted_document_ids),
                "upserted_chunks": 0,
            }

        deleted_chunks_count = 0
        for doc_id in deleted_document_ids:
            ids_to_delete = current_state[doc_id]["chunk_ids"]
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
                deleted_chunks_count += len(ids_to_delete)

        upserted_documents = 0
        upserted_chunks = 0
        for doc_id in changed_document_ids:
            existing_ids = current_state.get(doc_id, {}).get("chunk_ids", [])
            if existing_ids:
                collection.delete(ids=existing_ids)
                deleted_chunks_count += len(existing_ids)

            document = document_by_id[doc_id]
            chunks = chunk_text(
                document.clean_markdown,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
                source_file=document.extra_metadata.get("source_file", "unknown"),
                airline_name=document.airline_name,
                source_url=document.source_url,
                last_updated=document.last_updated or "",
                doc_hash=document.doc_hash,
                document_id=document.document_id,
                extra_metadata=document.extra_metadata,
            )
            if not chunks:
                continue

            chunk_texts = [item.text for item in chunks]
            embeddings = self._embedding_provider.embed_texts(chunk_texts)
            if len(embeddings) != len(chunks):
                raise ProviderError("Embeddings count does not match chunks count")

            collection.upsert(
                ids=[item.id for item in chunks],
                documents=chunk_texts,
                metadatas=[item.metadata for item in chunks],
                embeddings=embeddings,
            )
            upserted_documents += 1
            upserted_chunks += len(chunks)

        return {
            "upserted_documents": upserted_documents,
            "deleted_documents": len(deleted_document_ids),
            "upserted_chunks": upserted_chunks,
            "deleted_chunks": deleted_chunks_count,
        }

    def _load_processed_documents(
        self, *, airline_name: str | None
    ) -> list[SourceDocument]:
        if not self._processed_data_dir.exists():
            return []

        documents: list[SourceDocument] = []
        for file_path in sorted(self._processed_data_dir.rglob("*.json")):
            if file_path.name.endswith("_report.json"):
                continue

            payload = json.loads(file_path.read_text(encoding="utf-8"))
            if not _looks_like_source_document(payload):
                continue

            document = SourceDocument.from_dict(payload)
            if not document.clean_markdown.strip():
                continue
            if (
                airline_name
                and document.airline_name.lower() != airline_name.strip().lower()
            ):
                continue
            documents.append(document)

        return documents

    def _load_legacy_document(
        self, *, airline_name: str | None
    ) -> SourceDocument | None:
        if airline_name and airline_name.strip().lower() != "ryanair":
            return None
        if not self._legacy_source_path.exists():
            return None

        raw_text = self._legacy_source_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return None

        return SourceDocument(
            document_id="legacy-ryanair",
            airline_name="Ryanair",
            source_url=str(self._legacy_source_path),
            source_title=self._legacy_source_path.name,
            raw_text=raw_text,
            clean_markdown=raw_text,
            last_updated=None,
            fetched_at="",
            doc_hash=_sha256(raw_text),
            extra_metadata={"source_file": str(self._legacy_source_path)},
        )

    def _read_collection_state(self, collection: Any) -> dict[str, dict[str, Any]]:
        try:
            snapshot = collection.get(include=["metadatas"])
        except Exception:
            return {}

        ids = snapshot.get("ids", [])
        metadatas = snapshot.get("metadatas", [])
        state: dict[str, dict[str, Any]] = {}
        for chunk_id, metadata in zip(ids, metadatas):
            current_metadata = metadata or {}
            document_id = str(current_metadata.get("document_id", ""))
            if not document_id:
                continue

            doc_hash = str(current_metadata.get("doc_hash", ""))
            entry = state.setdefault(
                document_id, {"doc_hash": doc_hash, "chunk_ids": []}
            )
            if doc_hash:
                entry["doc_hash"] = doc_hash
            entry["chunk_ids"].append(chunk_id)

        return state

    def _get_collection(self, *, create: bool) -> Any:
        if create:
            return self._client.get_or_create_collection(
                name=self._settings.chroma_collection
            )
        return self._client.get_collection(name=self._settings.chroma_collection)


def _create_chroma_client(persist_dir: str) -> Any:
    try:
        chromadb_module = importlib.import_module("chromadb")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "chromadb package is not installed. Install dependencies with `pip install -e .`",
        ) from exc

    return chromadb_module.PersistentClient(path=persist_dir)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _looks_like_source_document(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False

    required_keys = {
        "document_id",
        "airline_name",
        "source_url",
        "raw_text",
        "clean_markdown",
        "doc_hash",
    }
    return required_keys.issubset(set(payload.keys()))

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

from airline_chatbot.config import Settings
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
        self._source_path = Path(source_path)
        self._client = _create_chroma_client(settings.chroma_persist_dir)

    def ensure_index(self) -> None:
        raw_text = self._read_source_text()
        source_hash = _sha256(raw_text)

        collection = self._get_collection(create=True)
        metadata = collection.metadata or {}
        current_hash = metadata.get("source_hash")
        documents_count = collection.count()

        should_rebuild = documents_count == 0 or current_hash != source_hash
        if not should_rebuild:
            return

        try:
            self._client.delete_collection(name=self._settings.chroma_collection)
        except Exception:
            pass

        collection = self._client.get_or_create_collection(
            name=self._settings.chroma_collection,
            metadata={
                "source_hash": source_hash,
                "source_file": str(self._source_path),
                "airline": "Ryanair",
            },
        )

        chunks = chunk_text(
            raw_text,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            source_file=str(self._source_path),
            airline="Ryanair",
        )
        if not chunks:
            return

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

    def _read_source_text(self) -> str:
        if not self._source_path.exists():
            raise FileNotFoundError(f"Source file not found: {self._source_path}")
        return self._source_path.read_text(encoding="utf-8")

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

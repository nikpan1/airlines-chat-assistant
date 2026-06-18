from __future__ import annotations

import importlib
from typing import Any

from airline_chatbot.config import Settings
from airline_chatbot.domain.models import RetrievedChunk
from airline_chatbot.providers.base import EmbeddingProvider


class ChromaRetriever:
    def __init__(
        self, *, settings: Settings, embedding_provider: EmbeddingProvider
    ) -> None:
        self._settings = settings
        self._embedding_provider = embedding_provider
        self._client = _create_chroma_client(settings.chroma_persist_dir)

    def retrieve(
        self,
        query: str,
        *,
        airline_name: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        query_embedding = self._embedding_provider.embed_query(query)
        collection = self._client.get_collection(name=self._settings.chroma_collection)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k or self._settings.top_k_retrieval,
            "include": ["documents", "distances", "metadatas"],
        }
        if airline_name:
            query_kwargs["where"] = _build_airline_where_clause(airline_name)

        result = collection.query(**query_kwargs)

        documents = _first(result.get("documents", []))
        distances = _first(result.get("distances", []))
        metadatas = _first(result.get("metadatas", []))

        items: list[RetrievedChunk] = []
        for document, distance, metadata in zip(documents, distances, metadatas):
            score = _distance_to_score(distance)
            items.append(
                RetrievedChunk(
                    text=document,
                    score=score,
                    metadata=metadata or {},
                ),
            )

        items.sort(key=lambda chunk: chunk.score, reverse=True)
        return items


def _build_airline_where_clause(airline_name: str) -> dict[str, Any]:
    variants = {
        airline_name.strip(),
        airline_name.strip().lower(),
        airline_name.strip().upper(),
        airline_name.strip().title(),
    }
    variants = {variant for variant in variants if variant}

    clauses: list[dict[str, str]] = []
    for metadata_key in ("airline_name", "airline"):
        for variant in sorted(variants):
            clauses.append({metadata_key: variant})

    if not clauses:
        return {"airline_name": airline_name}
    if len(clauses) == 1:
        return clauses[0]
    return {"$or": clauses}


def _first(values: list[Any]) -> list[Any]:
    if not values:
        return []
    return values[0]


def _distance_to_score(distance: float) -> float:
    return 1.0 / (1.0 + max(distance, 0.0))


def _create_chroma_client(persist_dir: str) -> Any:
    try:
        chromadb_module = importlib.import_module("chromadb")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "chromadb package is not installed. Install dependencies with `pip install -e .`",
        ) from exc

    return chromadb_module.PersistentClient(path=persist_dir)

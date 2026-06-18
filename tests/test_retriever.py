from airline_chatbot.config import Settings
from airline_chatbot.rag import retriever as retriever_module
from airline_chatbot.rag.retriever import ChromaRetriever


class FakeEmbeddingProvider:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]


class FakeCollection:
    def __init__(self) -> None:
        self.last_query_kwargs: dict[str, object] | None = None

    def query(self, **kwargs: object) -> dict[str, list[list[object]]]:
        self.last_query_kwargs = kwargs
        return {
            "documents": [["fragment 1", "fragment 2"]],
            "distances": [[0.2, 0.7]],
            "metadatas": [[{"source_file": "a.txt"}, {"source_file": "b.txt"}]],
        }


class FakeClient:
    def __init__(self) -> None:
        self.collection = FakeCollection()

    def get_collection(self, name: str) -> FakeCollection:
        assert name == "airline_rules"
        return self.collection


def test_retriever_returns_top_k_chunks(monkeypatch) -> None:
    fake_client = FakeClient()
    monkeypatch.setattr(
        retriever_module, "_create_chroma_client", lambda _: fake_client
    )

    settings = Settings(openai_api_key="test-key", llm_provider="openai", top_k=2)
    retriever = ChromaRetriever(
        settings=settings, embedding_provider=FakeEmbeddingProvider()
    )

    chunks = retriever.retrieve("pytanie o bagaz")

    assert len(chunks) == 2
    assert chunks[0].text == "fragment 1"
    assert chunks[0].metadata["source_file"] == "a.txt"
    assert chunks[0].score > chunks[1].score


def test_retriever_applies_airline_filter(monkeypatch) -> None:
    fake_client = FakeClient()
    monkeypatch.setattr(
        retriever_module, "_create_chroma_client", lambda _: fake_client
    )

    settings = Settings(openai_api_key="test-key", llm_provider="openai")
    retriever = ChromaRetriever(
        settings=settings, embedding_provider=FakeEmbeddingProvider()
    )

    retriever.retrieve("pytanie o bagaz", airline_name="Ryanair", top_k=7)

    assert fake_client.collection.last_query_kwargs is not None
    assert fake_client.collection.last_query_kwargs["n_results"] == 7
    where = fake_client.collection.last_query_kwargs["where"]
    assert isinstance(where, dict)
    assert "$or" in where
    assert {"airline_name": "Ryanair"} in where["$or"]
    assert {"airline": "Ryanair"} in where["$or"]

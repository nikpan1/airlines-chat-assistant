from airline_chatbot.config import Settings
from airline_chatbot.providers import factory


def test_factory_selects_openai_provider(monkeypatch) -> None:
    class FakeProvider:
        def __init__(self, settings: Settings) -> None:
            self.settings = settings

    monkeypatch.setattr(factory, "OpenAIProvider", FakeProvider)

    settings = Settings(openai_api_key="test-key", llm_provider="openai")
    llm_provider = factory.create_llm_provider(settings)
    embedding_provider = factory.create_embedding_provider(settings)

    assert isinstance(llm_provider, FakeProvider)
    assert isinstance(embedding_provider, FakeProvider)
    assert llm_provider.settings.llm_provider == "openai"

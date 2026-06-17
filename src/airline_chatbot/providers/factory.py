from __future__ import annotations

from airline_chatbot.config import Settings
from airline_chatbot.providers.base import EmbeddingProvider, LLMProvider, ProviderError
from airline_chatbot.providers.openai_provider import OpenAIProvider


def create_llm_provider(settings: Settings) -> LLMProvider:
    provider_name = settings.llm_provider.lower()
    if provider_name == "openai":
        return OpenAIProvider(settings)
    raise ProviderError(f"Unsupported LLM provider: {settings.llm_provider}")


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    provider_name = settings.llm_provider.lower()
    if provider_name == "openai":
        return OpenAIProvider(settings)
    raise ProviderError(f"Unsupported embedding provider: {settings.llm_provider}")

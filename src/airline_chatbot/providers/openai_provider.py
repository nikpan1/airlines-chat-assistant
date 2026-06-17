from __future__ import annotations

import importlib
from typing import Any

from airline_chatbot.config import Settings
from airline_chatbot.providers.base import EmbeddingProvider, LLMProvider, ProviderError


class OpenAIProvider(LLMProvider, EmbeddingProvider):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        try:
            openai_module = importlib.import_module("openai")
        except ModuleNotFoundError as exc:
            raise ProviderError(
                "OpenAI package is not installed. Install dependencies with `pip install -e .`",
            ) from exc

        OpenAI = getattr(openai_module, "OpenAI")
        self._client: Any = OpenAI(api_key=settings.openai_api_key)

    def generate_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._settings.openai_chat_model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            if not content:
                raise ProviderError("OpenAI returned an empty chat response")
            return content.strip()
        except ProviderError:
            raise
        except Exception as exc:  # pragma: no cover - depends on network/API
            raise ProviderError(f"OpenAI chat request failed: {exc}") from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            response = self._client.embeddings.create(
                model=self._settings.openai_embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as exc:  # pragma: no cover - depends on network/API
            raise ProviderError(f"OpenAI embeddings request failed: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        embeddings = self.embed_texts([text])
        if not embeddings:
            raise ProviderError("OpenAI returned empty embedding response")
        return embeddings[0]

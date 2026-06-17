# Architektura MVP

## Przeglad warstw

- `apps/streamlit_app`: warstwa UI (Streamlit), sesja czatu i render odpowiedzi.
- `services`: use-case aplikacyjny (`ChatService`) laczacy UI z pipeline RAG.
- `rag`: chunking, indeksowanie ChromaDB, retrieval i orchestracja zapytania.
- `providers`: adaptery LLM/embedding oraz factory do wyboru providera.
- `domain`: lekkie modele danych przenoszonych miedzy warstwami.

## Przeplyw danych

1. Uzytkownik wpisuje pytanie w Streamlit.
2. `ChatService.ask(...)` wywoluje `RagPipeline.run(...)`.
3. `ChromaRetriever` pobiera `top_k` chunkow z ChromaDB na podstawie embeddingu pytania.
4. Pipeline sklada prompt z kontekstem i zleca generacje odpowiedzi providerowi LLM.
5. UI wyswietla odpowiedz i cytowania (zrodlo + fragment + score).

## Granice modulow

- UI nie zna szczegolow providerow ani ChromaDB.
- `rag/*` nie zna Streamlit i nie renderuje danych.
- `providers/*` izoluje zewnetrzne API (OpenAI), co minimalizuje dryf zmian API.
- `config.py` centralizuje env i parametry runtime.

## Jak dodac nowego providera

1. Dodaj nowa implementacje w `src/airline_chatbot/providers/`, np. `anthropic_provider.py`.
2. Zaimplementuj te same interfejsy co OpenAI:
   - `LLMProvider.generate_answer(...)`
   - `EmbeddingProvider.embed_texts(...)`
   - `EmbeddingProvider.embed_query(...)`
3. Dodaj parametry konfiguracyjne i walidacje do `src/airline_chatbot/config.py`.
4. Rozszerz `src/airline_chatbot/providers/factory.py`, aby rozpoznawal nowy `LLM_PROVIDER`.
5. Sprawdz uruchomienie aplikacji i testy, bez zmian w `apps/streamlit_app/app.py` oraz `rag/*`.

# airline-chat-assistant

MVP asystenta czatu lotniczego opartego o Streamlit + OpenAI + RAG (ChromaDB).

## Quickstart

1. Utworz `.env` na bazie `.env.example` i ustaw `OPENAI_API_KEY`.
2. Zainstaluj projekt:

```bash
pip install -e .
```

3. Uruchom aplikacje:

```bash
streamlit run apps/streamlit_app/app.py
```

## Zmienne srodowiskowe

- `OPENAI_API_KEY` - wymagane dla OpenAI.
- `LLM_PROVIDER` - aktualnie: `openai`.
- `OPENAI_CHAT_MODEL` - domyslnie `gpt-4o-mini`.
- `OPENAI_EMBEDDING_MODEL` - domyslnie `text-embedding-3-small`.
- `CHROMA_PERSIST_DIR` - domyslnie `.chroma`.
- `CHROMA_COLLECTION` - domyslnie `airline_rules`.
- `CHUNK_SIZE` - domyslnie `1000`.
- `CHUNK_OVERLAP` - domyslnie `150`.
- `TOP_K` - domyslnie `4`.
- `SCORE_THRESHOLD` - domyslnie `0.35`.

## Testy

```bash
pytest -q
```

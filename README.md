# airline-chat-assistant

MVP asystenta czatu lotniczego opartego o Streamlit + OpenAI + RAG (ChromaDB).

## Quickstart

1. Utworz `.env` na bazie `.env.example` i ustaw `OPENAI_API_KEY`.
2. Zainstaluj projekt:

```bash
pip install -e .
```

3. Zainstaluj browser Playwright (wymagane dla ingestion):

```bash
python -m playwright install chromium
```

4. (Opcjonalnie) uruchom pipeline danych:

```bash
python -m airline_chatbot.ingestion.cli run-all --verbose
```

5. Uruchom aplikacje:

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
- `DATA_SOURCES_FILE` - domyslnie `data/sources.yaml`.
- `RAW_DATA_DIR` - domyslnie `data/raw`.
- `PROCESSED_DATA_DIR` - domyslnie `data/processed`.
- `INGEST_TIMEOUT_SECONDS` - domyslnie `20`.
- `INGEST_MAX_RETRIES` - domyslnie `2`.
- `INGEST_PLAYWRIGHT_TIMEOUT_MS` - domyslnie `45000`.
- `INGEST_PLAYWRIGHT_HEADLESS` - domyslnie `true`.
- `INGEST_PLAYWRIGHT_LOCALE` - domyslnie `pl-PL`.
- `INGEST_PLAYWRIGHT_BROWSER` - domyslnie `chromium`.

## CLI pipeline

- `python -m airline_chatbot.ingestion.cli fetch` - pobieranie i zapis snapshotow surowych.
- `python -m airline_chatbot.ingestion.cli clean` - czyszczenie i zapis markdown.
- `python -m airline_chatbot.ingestion.cli index` - chunking + embeddingi + Chroma.
- `python -m airline_chatbot.ingestion.cli run-all` - fetch + clean + index + raport.

Dostepne flagi dla kazdej komendy:

- `--airline <name>` - filtr po nazwie linii lotniczej.
- `--dry-run` - symulacja bez zapisu.
- `--verbose` - szczegolowe logi.

Raporty pipeline po zapisie:

- `data/raw/fetch_report.json` - status per zrodlo (`status`, `error_type`, `http_status`, `final_url`, `content_length`).
- `data/processed/clean_report.json` - status quality gate i wynik czyszczenia.
- `data/processed/pipeline_run_report.json` - podsumowanie calego `run-all`.

## Czyszczenie danych

```bash
python scripts/clean_data.py
```

Opcje:

- `--dry-run` - pokazuje co zostanie usuniete.
- `--include-chroma` - usuwa dodatkowo lokalny katalog `.chroma`.

## Testy

```bash
pytest -q
```

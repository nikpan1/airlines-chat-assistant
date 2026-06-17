# MVP 01 - zakres i uruchomienie

## Zakres

MVP dostarcza czat w Streamlit oparty o RAG na pojedynczym zrodle:

- plik: `data/example-ryanir.txt`,
- vector store: ChromaDB (persist),
- provider: OpenAI,
- odpowiedzi z cytowaniami,
- fallback: `Nie znalazłem takiej informacji w dostępnych regulaminach`.

## Uruchomienie

1. Skopiuj `.env.example` do `.env` i uzupelnij `OPENAI_API_KEY`.
2. Zainstaluj zaleznosci:

```bash
pip install -e .
```

3. Uruchom aplikacje:

```bash
streamlit run apps/streamlit_app/app.py
```

4. (Opcjonalnie) uruchom testy:

```bash
pytest -q
```

## Znane ograniczenia

- tylko jedno zrodlo danych (Ryanair),
- brak rerankingu i query rewriting,
- brak routingu po wielu liniach,
- brak rozszerzonej ewaluacji jakosci odpowiedzi.

# Airline Chat Assistant

## About

Airline Chat Assistant is a RAG-based passenger assistant that answers questions using airline terms and help center content.

It solves a practical problem: airline policies are long, fragmented, and hard to search quickly. The app returns both an answer and citations to the source content used.

Supported airlines:
- Ryanair
- Wizz Air
- LOT
- Lufthansa
- Enter Air
- KLM Royal Dutch Airlines

## Installation

1. Configure environment variables and set `OPENAI_API_KEY` in `.env`.
2. Install dependencies:

```bash
pip install -e .
python -m playwright install chromium
```

3. Clean local data (optional, recommended before full refresh):

```bash
python scripts/clean_data.py
```

4. Run ingestion:

```bash
python -m airline_chatbot.ingestion.cli run-all --verbose
```

5. Start the app:

```bash
python -m streamlit run apps/streamlit_app/app.py
```

## Technical Concepts

- **Active airline routing** - the system detects the target airline and keeps that context.
- **Context inheritance from chat history** - short follow-ups reuse the airline from previous turns.
- **Metadata-filtered retrieval** - retrieval is constrained by `airline_name/airline`.
- **Airline alias mapping** - different name variants map to canonical airline values.
- **Query rewriting** - user questions are rewritten into a fuller retrieval query.
- **Topical query expansion** - difficult topics get additional keyword hints.
- **Two-level `top_k`** - larger retrieval candidate set, smaller LLM context set.
- **Heuristic reranking** - candidates are re-sorted by query fit and airline consistency.
- **Fuzzy token matching** - matching remains robust to encoding and text artifacts.
- **Prompt guardrails** - strict rule against mixing facts across airlines.
- **Explicit answer labeling** - responses can include `Applies to airline: X`.
- **Controlled fallback** - fallback is used only when relevant context is missing.
- **Used-chunk citations only** - citations are generated from chunks actually used.
- **Citation deduplication** - duplicate citations are removed by document and section.
- **Diagnostic logging** - traces airline detection, rewrite, retrieval size, and citation sources.
- **Quality metrics** - `airline_precision@k`, `fallback_correctness`, `citation_consistency`.
- **Chat regression tests** - multi-turn and edge-case tests prevent regressions.

## Project Architecture

```mermaid
flowchart TB
    subgraph App[Chat application]
        U[User]
        UI[Streamlit UI]
        CS[ChatService]
        RP[RagPipeline]
        RET[ChromaRetriever]
        DB[(ChromaDB)]
        LLM[OpenAI Chat Model]

        U --> UI --> CS --> RP
        RP --> RET --> DB
        RP --> LLM
        RP --> UI
        UI --> U
    end

    subgraph Ingest[Ingestion stage]
        SRC[data/sources.yaml]
        FETCH[Fetch: HTML/PDF]
        CLEAN[Clean + normalize Markdown]
        CHUNK[Chunking]
        EMB[Embeddings]
        INDEX[Index to Chroma]

        SRC --> FETCH --> CLEAN --> CHUNK --> EMB --> INDEX
        INDEX --> DB
    end
```

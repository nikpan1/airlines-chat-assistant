from airline_chatbot.rag.chunking import chunk_text


def test_chunking_creates_overlap_and_metadata() -> None:
    text = "abcdefghij"

    chunks = chunk_text(
        text,
        chunk_size=4,
        chunk_overlap=1,
        source_file="data/example-ryanir.txt",
    )

    assert [chunk.text for chunk in chunks] == ["abcd", "defg", "ghij"]
    assert chunks[0].metadata["source_file"] == "data/example-ryanir.txt"
    assert chunks[0].metadata["airline"] == "Ryanair"
    assert chunks[0].metadata["airline_name"] == "Ryanair"
    assert chunks[0].metadata["source_url"] == ""
    assert chunks[0].metadata["doc_hash"] == ""
    assert chunks[1].metadata["chunk_index"] == 1


def test_chunking_includes_document_metadata_fields() -> None:
    text = "# Bagaz\n\nReguly bagazu podrecznego i rejestrowanego."

    chunks = chunk_text(
        text,
        chunk_size=64,
        chunk_overlap=8,
        source_file="data/processed/ryanair/doc.md",
        airline_name="Ryanair",
        source_url="https://example.com/terms",
        last_updated="2026-01-01",
        doc_hash="abc123",
        document_id="ryanair_terms",
    )

    assert chunks
    metadata = chunks[0].metadata
    assert metadata["airline_name"] == "Ryanair"
    assert metadata["source_url"] == "https://example.com/terms"
    assert metadata["last_updated"] == "2026-01-01"
    assert metadata["doc_hash"] == "abc123"
    assert metadata["document_id"] == "ryanair_terms"

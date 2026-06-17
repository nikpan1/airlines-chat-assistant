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
    assert chunks[1].metadata["chunk_index"] == 1

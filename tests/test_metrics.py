from __future__ import annotations

from airline_chatbot.rag.metrics import (
    airline_precision_at_k,
    citation_consistency,
    fallback_correctness,
)


def test_airline_precision_at_k() -> None:
    score = airline_precision_at_k(
        ["Ryanair", "Ryanair", "Lufthansa", "Ryanair"],
        "Ryanair",
        k=3,
    )
    assert score == 2 / 3


def test_fallback_correctness() -> None:
    assert (
        fallback_correctness(
            expected_fallback=True,
            returned_answer="Nie znalazłem takiej informacji w dostępnych regulaminach",
        )
        == 1.0
    )
    assert (
        fallback_correctness(
            expected_fallback=False,
            returned_answer="Nie znalazłem takiej informacji w dostępnych regulaminach",
        )
        == 0.0
    )


def test_citation_consistency() -> None:
    score = citation_consistency(["Ryanair", "Ryanair", "KLM"], "Ryanair")
    assert score == 2 / 3

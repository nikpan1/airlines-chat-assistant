from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from airline_chatbot.rag.pipeline import (
    _detect_airline_name,
    _resolve_active_airline,
    _rewrite_query,
)


@pytest.mark.parametrize(
    ("question", "expected_airline"),
    [
        ("Jak wyglada polityka Ryanair jak chodzi o kobiety w ciazy", "Ryanair"),
        ("Czy Ryanair pozwala na bagaz 10kg?", "Ryanair"),
        ("Jakie sa zasady Wizz Air dla bagazu podrecznego?", "Wizz Air"),
        ("wizzair - czy mozna zabrac instrument muzyczny?", "Wizz Air"),
        ("Wizz ma limity dla niemowlat?", "Wizz Air"),
        ("Czy LOT wymaga odprawy online?", "LOT"),
        ("Jak to dziala w PLL LOT?", "LOT"),
        ("Polskie Linie Lotnicze LOT - zmiana biletu", "LOT"),
        ("Co mowi Lufthansa o bagazu podrecznym?", "Lufthansa"),
        ("lufthansa i przewoz zwierzat", "Lufthansa"),
        ("Jak Enter Air podchodzi do kobiet w ciazy?", "Enter Air"),
        ("enterair - przewoz fotelika", "Enter Air"),
        ("KLM - limity bagazu rejestrowanego", "KLM Royal Dutch Airlines"),
        ("Czy klm dopuszcza deskorolke elektryczna?", "KLM Royal Dutch Airlines"),
        ("Jaki jest limit bagazu?", None),
        ("Czy przewoz psa jest mozliwy?", None),
        ("Jakie dokumenty do podrozy dziecka?", None),
        ("Co z bagazem sportowym?", None),
        ("Ile kosztuje nadbagaz?", None),
        ("Jak dziala odprawa?", None),
    ],
)
def test_regression_airline_detection(
    question: str, expected_airline: str | None
) -> None:
    assert _detect_airline_name(question) == expected_airline


def test_regression_follow_up_inherits_airline_from_history() -> None:
    history: Sequence[Mapping[str, Any]] = [
        {
            "role": "user",
            "content": "Jak wyglada polityka Ryanair jak chodzi o kobiety w ciazy",
        },
        {
            "role": "assistant",
            "content": "Dotyczy linii: Ryanair\n\nTo zalezy od tygodnia ciazy.",
        },
        {"role": "user", "content": "kobiety w ciazy"},
    ]

    assert _resolve_active_airline("kobiety w ciazy", history) == "Ryanair"


def test_regression_pregnancy_query_is_expanded_for_retrieval() -> None:
    rewritten = _rewrite_query(
        "Jak wyglada polityka Ryanair jak chodzi o kobiety w ciazy",
        [],
        "Ryanair",
    )

    assert "zdolnosc do lotu" in rewritten
    assert "medif" in rewritten

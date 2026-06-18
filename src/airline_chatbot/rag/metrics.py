from __future__ import annotations

from collections.abc import Sequence


def airline_precision_at_k(
    retrieved_airlines: Sequence[str],
    expected_airline: str,
    *,
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")
    if not retrieved_airlines:
        return 0.0

    expected = expected_airline.strip().lower()
    top_k = [airline.strip().lower() for airline in retrieved_airlines[:k]]
    if not top_k:
        return 0.0

    correct = sum(1 for airline in top_k if airline == expected)
    return correct / len(top_k)


def fallback_correctness(*, expected_fallback: bool, returned_answer: str) -> float:
    is_fallback = "nie znalaz" in returned_answer.strip().lower()
    return 1.0 if is_fallback == expected_fallback else 0.0


def citation_consistency(
    citation_airlines: Sequence[str],
    answer_airline: str,
) -> float:
    if not citation_airlines:
        return 0.0

    expected = answer_airline.strip().lower()
    normalized = [airline.strip().lower() for airline in citation_airlines]
    consistent = sum(1 for airline in normalized if airline == expected)
    return consistent / len(normalized)

""" Compare the tool's labels with human notes."""
from __future__ import annotations

from collections import Counter


def percent_agreement(a: list[str], b: list[str]) -> float:

    if len(a) != len(b):
        raise ValueError("label lists must be the same length")
    if len(a) == 0:
        raise ValueError("label lists are empty")
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / len(a)


def cohens_kappa(a: list[str], b: list[str]) -> float:

    po = percent_agreement(a, b)
    n = len(a)
    count_a = Counter(a)
    count_b = Counter(b)
    pe = sum((count_a[label] / n) * (count_b[label] / n) for label in count_a)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)

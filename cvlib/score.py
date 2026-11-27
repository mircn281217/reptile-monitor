"""Compare the tool's labels with your own notes, one label per time step."""
from __future__ import annotations

from collections import Counter


def percent_agreement(a: list[str], b: list[str]) -> float:
    """Fraction of positions where the two label lists match, from 0.0 to 1.0.

    Raise ValueError if the lists have different lengths.
    """
    if len(a) != len(b):
        raise ValueError("label lists must be the same length")
    if len(a) == 0:
        raise ValueError("label lists are empty")
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / len(a)


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Agreement beyond chance. 1.0 is perfect, 0 is what chance alone would give, negative is worse.

    kappa = (po - pe) / (1 - pe)
    po = the observed agreement (percent_agreement).
    pe = the agreement expected by chance: for each label, multiply how often list a uses it by how
    often list b uses it, then add up over all labels.
    If pe is 1 (both lists use one single label), return 1.0 when they match and 0.0 otherwise.
    Raise ValueError if the lists have different lengths.
    """
    po = percent_agreement(a, b)
    n = len(a)
    count_a = Counter(a)
    count_b = Counter(b)
    pe = sum((count_a[label] / n) * (count_b[label] / n) for label in count_a)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)

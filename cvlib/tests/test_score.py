import math
from score import percent_agreement, cohens_kappa


def test_percent_agreement():
    a = ["walking", "walking", "stationary", "stationary"]
    b = ["walking", "stationary", "stationary", "stationary"]
    assert percent_agreement(a, b) == 0.75


def test_kappa_worked_example():
    # observed agreement 0.75; chance agreement 0.5*0.25 + 0.5*0.75 = 0.5; kappa = (0.75 - 0.5) / (1 - 0.5)
    a = ["w", "w", "s", "s"]
    b = ["w", "s", "s", "s"]
    assert math.isclose(cohens_kappa(a, b), 0.5)


def test_kappa_perfect_and_opposite():
    a = ["w", "w", "s", "s"]
    assert math.isclose(cohens_kappa(a, a), 1.0)
    flipped = ["s", "s", "w", "w"]
    assert math.isclose(cohens_kappa(a, flipped), -1.0)


def test_kappa_all_one_class_identical_is_one():
    a = ["s", "s", "s"]
    assert cohens_kappa(a, a) == 1.0


def test_length_mismatch_raises():
    import pytest
    with pytest.raises(ValueError):
        percent_agreement(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        cohens_kappa(["a"], ["a", "b"])

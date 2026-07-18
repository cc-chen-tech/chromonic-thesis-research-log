import math

import numpy as np
import pytest

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.odf import onsager_legendre_eigenvalue


def _independent_even_spectrum(degree: int) -> float:
    n = degree // 2
    log_magnitude = (
        math.log(math.pi)
        + math.lgamma(2 * n + 1)
        + math.lgamma(2 * n - 1)
        - (4 * n + 1) * math.log(2.0)
        - 2.0 * math.lgamma(n + 1)
        - math.lgamma(n)
        - math.lgamma(n + 2)
    )
    return -math.exp(log_magnitude)


def test_public_onsager_spectrum_matches_high_degree_closed_form() -> None:
    assert onsager_legendre_eigenvalue(0) == pytest.approx(math.pi / 4.0)
    for degree in (2, 4, 20, 40, 60, 80, 120, 400):
        observed = onsager_legendre_eigenvalue(degree)
        expected = _independent_even_spectrum(degree)
        assert observed < 0.0
        assert observed == pytest.approx(expected, rel=5e-13, abs=0.0)


def test_public_onsager_spectrum_obeys_exact_recurrence_to_degree_4000() -> None:
    previous = onsager_legendre_eigenvalue(2)
    for degree in range(4, 4002, 2):
        n = degree // 2
        current = onsager_legendre_eigenvalue(degree)
        expected_ratio = (
            (2 * n - 3) * (2 * n - 1) / (4.0 * n * (n + 1))
        )
        assert current < 0.0
        assert current / previous == pytest.approx(
            expected_ratio,
            rel=2e-11,
            abs=2e-14,
        )
        previous = current


def test_public_onsager_spectrum_keeps_odd_modes_zero() -> None:
    for degree in (1, 3, 19, 101, 3999):
        assert onsager_legendre_eigenvalue(degree) == 0.0


def test_chapter6_closed_form_delegates_to_public_spectrum() -> None:
    for degree in range(2, 402, 2):
        assert chapter6_onsager_even_eigenvalue_closed_form(
            degree
        ) == onsager_legendre_eigenvalue(degree)

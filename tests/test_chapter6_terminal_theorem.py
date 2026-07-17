import numpy as np
import pytest

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
    evaluate_chapter6_onsager_terminal_spectrum,
)
from chromonic.odf import onsager_legendre_eigenvalue


def test_closed_form_spectrum_matches_existing_onsager_normalization():
    for degree in range(2, 22, 2):
        assert chapter6_onsager_even_eigenvalue_closed_form(
            degree
        ) == pytest.approx(
            onsager_legendre_eigenvalue(degree),
            rel=1e-7,
            abs=1e-11,
        )


def test_terminal_spectrum_satisfies_exact_recurrence():
    result = evaluate_chapter6_onsager_terminal_spectrum(20)

    assert np.array_equal(result.degrees, np.arange(2, 22, 2))
    assert np.isnan(result.recurrence_ratios[0])
    for index, degree in enumerate(result.degrees[1:], start=1):
        n = int(degree) // 2
        expected = ((2 * n - 3) * (2 * n - 1)) / (4 * n * (n + 1))
        assert result.recurrence_ratios[index] == pytest.approx(
            expected,
            rel=0.0,
            abs=2e-14,
        )
    assert result.status == "chapter6_onsager_terminal_spectrum_evaluated"
    assert not result.degrees.flags.writeable
    assert not result.eigenvalues.flags.writeable
    assert not result.scaled_eigenvalues.flags.writeable


def test_scaled_terminal_spectrum_converges_monotonically_to_one():
    result = evaluate_chapter6_onsager_terminal_spectrum(
        maximum_degree=400,
        minimum_degree=20,
    )

    assert np.all(result.eigenvalues < 0.0)
    assert np.all(np.diff(result.scaled_eigenvalues) > 0.0)
    assert np.all(result.scaled_eigenvalues < 1.0)
    assert result.scaled_eigenvalues[-1] > 0.996
    assert result.maximum_asymptotic_error < 0.005


@pytest.mark.parametrize("degree", [True, 2.0, "2"])
def test_closed_form_spectrum_rejects_noninteger_degrees(degree):
    with pytest.raises(TypeError, match="integer"):
        chapter6_onsager_even_eigenvalue_closed_form(degree)


@pytest.mark.parametrize("degree", [-2, 0, 1, 3, 5])
def test_closed_form_spectrum_rejects_nonpositive_or_odd_degrees(degree):
    with pytest.raises(ValueError, match="positive and even"):
        chapter6_onsager_even_eigenvalue_closed_form(degree)


@pytest.mark.parametrize(
    ("maximum_degree", "minimum_degree"),
    [
        (True, 2),
        (4.0, 2),
        (0, 2),
        (3, 2),
        (4, 0),
        (4, 3),
        (2, 4),
    ],
)
def test_terminal_spectrum_rejects_invalid_intervals(
    maximum_degree,
    minimum_degree,
):
    error = TypeError if isinstance(maximum_degree, (bool, float)) else ValueError
    with pytest.raises(error):
        evaluate_chapter6_onsager_terminal_spectrum(
            maximum_degree=maximum_degree,
            minimum_degree=minimum_degree,
        )

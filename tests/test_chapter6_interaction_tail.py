import math

import numpy as np
import pytest

from chromonic.chapter6_interaction_tail import (
    chapter6_annealed_second_moment_bound,
    chapter6_onsager_weighted_tail_bound,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


def test_onsager_weighted_tail_encloses_exact_recurrence_sum():
    result = chapter6_onsager_weighted_tail_bound(
        12,
        terminal_degree=400,
    )
    direct = sum(
        (2 * degree + 1)
        * -chapter6_onsager_even_eigenvalue_closed_form(degree)
        for degree in range(14, 402, 2)
    )

    assert result.maximum_degree == 12
    assert result.terminal_degree == 400
    assert result.partial_weighted_tail == pytest.approx(direct, rel=2e-14)
    assert direct < result.recurrence_tail_upper_bound
    assert (
        result.recurrence_tail_upper_bound
        <= result.universal_tail_upper_bound
    )
    assert result.universal_tail_upper_bound == pytest.approx(
        1.0 / 12.0 + 1.0 / 576.0
    )
    assert result.closed
    assert result.status == "chapter6_onsager_weighted_tail_bound_closed"
    assert not result.degrees.flags.writeable
    assert not result.eigenvalues.flags.writeable
    assert not result.weighted_terms.flags.writeable


def test_onsager_even_spectrum_obeys_inverse_cube_envelope():
    for degree in range(4, 202, 2):
        magnitude = -chapter6_onsager_even_eigenvalue_closed_form(degree)
        assert 0.0 < magnitude <= degree**-3


@pytest.mark.parametrize(
    ("maximum_degree", "terminal_degree", "error"),
    [
        (True, 400, TypeError),
        (3, 400, ValueError),
        (0, 400, ValueError),
        (12, True, TypeError),
        (12, 399, ValueError),
        (12, 12, ValueError),
        (12, 10, ValueError),
    ],
)
def test_onsager_weighted_tail_rejects_invalid_degrees(
    maximum_degree,
    terminal_degree,
    error,
):
    with pytest.raises(error):
        chapter6_onsager_weighted_tail_bound(
            maximum_degree,
            terminal_degree=terminal_degree,
        )


def test_annealed_second_moment_bound_dominates_positive_spectral_mixture():
    ratios = np.array([0.2, 0.5, 0.8])
    weights = np.array([0.3, 0.4, 0.7])
    molecular_density = float(
        np.sum(weights * ratios / (1.0 - ratios) ** 2)
    )
    second_length_moment = float(
        np.sum(
            weights
            * ratios
            * (1.0 + ratios)
            / (1.0 - ratios) ** 3
        )
    )

    result = chapter6_annealed_second_moment_bound(
        molecular_density,
        math.log(float(np.max(ratios))),
    )

    assert result.dominant_ratio == pytest.approx(0.8)
    assert second_length_moment <= result.second_length_moment_upper_bound
    assert result.second_length_moment_upper_bound == pytest.approx(
        molecular_density * 1.8 / 0.2
    )
    assert result.status == "chapter6_annealed_second_moment_bound_closed"


@pytest.mark.parametrize(
    ("density", "tail_exponent", "error"),
    [
        (True, -0.2, TypeError),
        (0.0, -0.2, ValueError),
        (-1.0, -0.2, ValueError),
        (np.nan, -0.2, ValueError),
        (1.0, True, TypeError),
        (1.0, 0.0, ValueError),
        (1.0, 0.1, ValueError),
        (1.0, np.nan, ValueError),
        (1.0, np.inf, ValueError),
    ],
)
def test_annealed_second_moment_bound_rejects_invalid_inputs(
    density,
    tail_exponent,
    error,
):
    with pytest.raises(error):
        chapter6_annealed_second_moment_bound(density, tail_exponent)

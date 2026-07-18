import math

import numpy as np
import pytest

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_marginal_smoothing import (
    chapter6_isotropic_wlc_tail_bound,
    chapter6_ordered_marginal_tail_bound,
)


def test_ordered_marginal_tail_uses_first_unresolved_onsager_mode():
    result = chapter6_ordered_marginal_tail_bound(
        maximum_degree=12,
        molecular_density=2.0,
        angular_excluded_scale=0.7,
        second_length_moment=9.0,
        density_cap=3.0,
    )
    degree = 14
    prefactor = 2.0 * 0.7 * 2.0 * 9.0 * 3.0
    exact = prefactor * -chapter6_onsager_even_eigenvalue_closed_form(degree)
    inverse_cube = prefactor / degree**3

    assert result.maximum_degree == 12
    assert result.next_even_degree == degree
    assert result.molecular_density == pytest.approx(2.0)
    assert result.angular_excluded_scale == pytest.approx(0.7)
    assert result.second_length_moment == pytest.approx(9.0)
    assert result.density_cap == pytest.approx(3.0)
    assert result.onsager_magnitude == pytest.approx(
        -chapter6_onsager_even_eigenvalue_closed_form(degree)
    )
    assert result.exact_spectrum_tail_bound == pytest.approx(exact)
    assert result.inverse_cube_tail_bound == pytest.approx(inverse_cube)
    assert result.exact_spectrum_tail_bound <= result.inverse_cube_tail_bound
    assert result.closed
    assert result.status == "chapter6_ordered_marginal_tail_bound_closed"


@pytest.mark.parametrize(
    ("maximum_degree", "density", "scale", "second", "cap", "error"),
    [
        (True, 1.0, 0.7, 2.0, 1.0, TypeError),
        (3, 1.0, 0.7, 2.0, 1.0, ValueError),
        (0, 1.0, 0.7, 2.0, 1.0, ValueError),
        (4, True, 0.7, 2.0, 1.0, TypeError),
        (4, 0.0, 0.7, 2.0, 1.0, ValueError),
        (4, np.nan, 0.7, 2.0, 1.0, ValueError),
        (4, 1.0, True, 2.0, 1.0, TypeError),
        (4, 1.0, 0.0, 2.0, 1.0, ValueError),
        (4, 1.0, np.inf, 2.0, 1.0, ValueError),
        (4, 1.0, 0.7, True, 1.0, TypeError),
        (4, 1.0, 0.7, -1.0, 1.0, ValueError),
        (4, 1.0, 0.7, np.nan, 1.0, ValueError),
        (4, 1.0, 0.7, 2.0, True, TypeError),
        (4, 1.0, 0.7, 2.0, 0.0, ValueError),
        (4, 1.0, 0.7, 2.0, math.inf, ValueError),
    ],
)
def test_ordered_marginal_tail_rejects_invalid_inputs(
    maximum_degree,
    density,
    scale,
    second,
    cap,
    error,
):
    with pytest.raises(error):
        chapter6_ordered_marginal_tail_bound(
            maximum_degree,
            density,
            scale,
            second,
            cap,
        )


def test_isotropic_wlc_tail_uses_exact_diffusive_susceptibility_bound():
    result = chapter6_isotropic_wlc_tail_bound(
        maximum_degree=8,
        molecular_density=1.7,
        angular_excluded_scale=0.7,
        persistence_length=10.0,
    )
    degree = 10
    omega = degree * (degree + 1.0) / 20.0
    susceptibility = 2.0 * 1.7 / omega
    onsager_magnitude = float(
        -chapter6_onsager_even_eigenvalue_closed_form(degree)
    )
    exact = 2.0 * 0.7 * 1.7 * onsager_magnitude * susceptibility
    inverse_cube = (
        8.0 * 0.7 * 1.7**2 * 10.0 / (degree**4 * (degree + 1.0))
    )

    assert result.maximum_degree == 8
    assert result.next_even_degree == degree
    assert result.molecular_density == pytest.approx(1.7)
    assert result.angular_excluded_scale == pytest.approx(0.7)
    assert result.persistence_length == pytest.approx(10.0)
    assert result.diffusion_rate == pytest.approx(omega)
    assert result.susceptibility_upper_bound == pytest.approx(susceptibility)
    assert result.onsager_magnitude == pytest.approx(onsager_magnitude)
    assert result.exact_spectrum_tail_bound == pytest.approx(exact)
    assert result.inverse_cube_tail_bound == pytest.approx(inverse_cube)
    assert result.exact_spectrum_tail_bound <= result.inverse_cube_tail_bound
    assert result.closed
    assert result.status == "chapter6_isotropic_wlc_tail_bound_closed"


def test_isotropic_susceptibility_bound_dominates_direct_chain_sum():
    lengths = np.arange(1.0, 7.0)
    aggregate_densities = np.array([0.3, 0.18, 0.09, 0.04, 0.015, 0.004])
    molecular_density = float(np.dot(lengths, aggregate_densities))
    persistence_length = 6.5
    result = chapter6_isotropic_wlc_tail_bound(
        maximum_degree=4,
        molecular_density=molecular_density,
        angular_excluded_scale=0.5,
        persistence_length=persistence_length,
    )
    omega = result.diffusion_rate
    direct = float(
        2.0
        * np.sum(
            aggregate_densities
            * (
                lengths / omega
                - (1.0 - np.exp(-omega * lengths)) / omega**2
            )
        )
    )

    assert direct > 0.0
    assert direct <= result.susceptibility_upper_bound


@pytest.mark.parametrize(
    ("maximum_degree", "density", "scale", "persistence", "error"),
    [
        (True, 1.0, 0.7, 10.0, TypeError),
        (3, 1.0, 0.7, 10.0, ValueError),
        (0, 1.0, 0.7, 10.0, ValueError),
        (4, True, 0.7, 10.0, TypeError),
        (4, 0.0, 0.7, 10.0, ValueError),
        (4, np.nan, 0.7, 10.0, ValueError),
        (4, 1.0, True, 10.0, TypeError),
        (4, 1.0, -0.7, 10.0, ValueError),
        (4, 1.0, np.inf, 10.0, ValueError),
        (4, 1.0, 0.7, True, TypeError),
        (4, 1.0, 0.7, 0.0, ValueError),
        (4, 1.0, 0.7, np.nan, ValueError),
    ],
)
def test_isotropic_wlc_tail_rejects_invalid_inputs(
    maximum_degree,
    density,
    scale,
    persistence,
    error,
):
    with pytest.raises(error):
        chapter6_isotropic_wlc_tail_bound(
            maximum_degree,
            density,
            scale,
            persistence,
        )

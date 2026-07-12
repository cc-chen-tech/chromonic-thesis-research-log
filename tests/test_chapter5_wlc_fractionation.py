import numpy as np
import pytest

from chromonic.chapter5_wlc_bifurcation import (
    wlc_single_chain_susceptibility,
)
from chromonic.chapter5_wlc_fractionation import (
    evaluate_chapter5_wlc_finite_fractionation,
    wlc_quadratic_log_partition_coefficient,
)


def test_quadratic_partition_coefficient_is_half_length_susceptibility():
    lengths = np.arange(1, 20, dtype=float)
    susceptibility = wlc_single_chain_susceptibility(
        lengths=lengths,
        angular_degree=2,
        persistence_length=7.0,
    )
    coefficient = wlc_quadratic_log_partition_coefficient(
        lengths=lengths,
        angular_degree=2,
        persistence_length=7.0,
    )

    assert np.allclose(coefficient, 0.5 * lengths * susceptibility)


@pytest.mark.parametrize("geometric_ratio", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("persistence_length", [3.0, 10.0, 100.0])
def test_finite_fractionation_has_one_mass_conserving_crossover(
    geometric_ratio,
    persistence_length,
):
    lengths = np.arange(1, 81, dtype=float)
    densities = geometric_ratio**lengths
    state = evaluate_chapter5_wlc_finite_fractionation(
        lengths=lengths,
        aggregate_densities=densities,
        angular_degree=2,
        persistence_length=persistence_length,
    )
    signs = np.sign(state.population_log_shift_coefficients)
    nonzero_signs = signs[signs != 0.0]
    sign_changes = np.count_nonzero(np.diff(nonzero_signs) != 0.0)

    assert np.all(np.diff(state.single_chain_susceptibilities) > 0.0)
    assert state.molecular_mass_shift_residual == pytest.approx(
        0.0,
        abs=2e-12,
    )
    assert sign_changes == 1
    assert state.last_depleted_length < state.first_enriched_length
    assert state.mean_length_field_coefficient > 0.0
    assert state.mean_length_order_coefficient > 0.0
    assert state.effective_susceptibility > 0.0


def test_fractionation_coefficients_vanish_for_monodisperse_support():
    state = evaluate_chapter5_wlc_finite_fractionation(
        lengths=np.array([4.0]),
        aggregate_densities=np.array([0.3]),
        angular_degree=2,
        persistence_length=10.0,
    )

    assert state.population_log_shift_coefficients[0] == pytest.approx(0.0)
    assert state.mean_length_field_coefficient == pytest.approx(0.0)
    assert state.mean_length_order_coefficient == pytest.approx(0.0)
    assert state.last_depleted_length is None
    assert state.first_enriched_length is None

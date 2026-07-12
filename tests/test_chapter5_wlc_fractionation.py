import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_bifurcation import (
    wlc_single_chain_susceptibility,
)
from chromonic.chapter5_wlc_fractionation import (
    evaluate_chapter5_wlc_finite_fractionation,
    evaluate_chapter5_wlc_infinite_fractionation,
    chapter5_wlc_rigid_fractionation_coefficient,
    solve_chapter5_wlc_imposed_field_mass,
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


@pytest.mark.parametrize(
    ("geometric_ratio", "persistence_length"),
    [(0.2, 3.0), (0.72, 8.0), (0.93, 30.0)],
)
def test_infinite_fractionation_matches_direct_geometric_sums(
    geometric_ratio,
    persistence_length,
):
    lengths = np.arange(1, 4000, dtype=float)
    densities = geometric_ratio**lengths
    susceptibility = wlc_single_chain_susceptibility(
        lengths=lengths,
        angular_degree=2,
        persistence_length=persistence_length,
    )
    partition = 0.5 * lengths * susceptibility
    s0 = np.sum(densities)
    s1 = np.dot(lengths, densities)
    s2 = np.dot(lengths**2, densities)
    lambda_shift = np.dot(lengths * densities, partition) / s2
    direct_field_coefficient = (
        lambda_shift * s1 / s0 - np.dot(densities, partition) / s0
    )
    direct_susceptibility = np.dot(
        lengths * densities,
        susceptibility,
    ) / s1
    state = evaluate_chapter5_wlc_infinite_fractionation(
        geometric_ratio=geometric_ratio,
        angular_degree=2,
        persistence_length=persistence_length,
    )

    assert state.mean_length_field_coefficient == pytest.approx(
        direct_field_coefficient,
        rel=2e-12,
    )
    assert state.effective_susceptibility == pytest.approx(
        direct_susceptibility,
        rel=2e-12,
    )
    assert state.mean_length_order_coefficient == pytest.approx(
        5.0 * direct_field_coefficient / direct_susceptibility**2,
        rel=3e-12,
    )


def test_rigid_fractionation_coefficient_has_closed_form():
    mean_length = 3.4
    state = chapter5_wlc_rigid_fractionation_coefficient(mean_length)

    assert state.mean_length_field_coefficient == pytest.approx(
        mean_length**2 * (mean_length - 1.0) / (2.0 * mean_length - 1.0)
    )
    assert state.mean_length_order_coefficient == pytest.approx(
        5.0
        * mean_length**2
        * (mean_length - 1.0)
        / (2.0 * mean_length - 1.0) ** 3
    )


def test_long_geometric_chain_fractionation_tends_to_five_eighths():
    persistence_length = 10.0
    rate = 3.0 / persistence_length
    state = evaluate_chapter5_wlc_infinite_fractionation(
        geometric_ratio=1.0 - 1e-9,
        angular_degree=2,
        persistence_length=persistence_length,
    )

    assert state.mean_length_field_coefficient == pytest.approx(
        1.0 / (2.0 * rate**2),
        rel=2e-7,
    )
    assert state.mean_length_order_coefficient == pytest.approx(
        5.0 / 8.0,
        rel=2e-7,
    )


def test_infinite_fractionation_is_continuous_at_rigid_limit():
    ratio = 0.55
    mean_length = 1.0 / (1.0 - ratio)
    finite = evaluate_chapter5_wlc_infinite_fractionation(
        geometric_ratio=ratio,
        angular_degree=2,
        persistence_length=1e8,
    )
    rigid = chapter5_wlc_rigid_fractionation_coefficient(mean_length)

    assert finite.mean_length_field_coefficient == pytest.approx(
        rigid.mean_length_field_coefficient,
        rel=2e-7,
    )
    assert finite.mean_length_order_coefficient == pytest.approx(
        rigid.mean_length_order_coefficient,
        rel=2e-7,
    )


def test_full_propagator_mean_length_has_predicted_quadratic_response():
    basis = even_legendre_wlc_basis(8, 160)
    lengths = np.arange(1, 121, dtype=float)
    molecular_density = 2.0
    ratio = 0.5
    reference = evaluate_chapter5_wlc_finite_fractionation(
        lengths=lengths,
        aggregate_densities=ratio**lengths,
        angular_degree=2,
        persistence_length=10.0,
    )
    field_amplitude = 2e-3
    plus = solve_chapter5_wlc_imposed_field_mass(
        basis=basis,
        lengths=lengths,
        molecular_density=molecular_density,
        field_coefficients=np.array([field_amplitude, 0.0, 0.0, 0.0]),
        beta=1.0,
        stacking_energy=0.0,
        persistence_length=10.0,
    )
    minus = solve_chapter5_wlc_imposed_field_mass(
        basis=basis,
        lengths=lengths,
        molecular_density=molecular_density,
        field_coefficients=np.array([-field_amplitude, 0.0, 0.0, 0.0]),
        beta=1.0,
        stacking_energy=0.0,
        persistence_length=10.0,
    )
    zero = solve_chapter5_wlc_imposed_field_mass(
        basis=basis,
        lengths=lengths,
        molecular_density=molecular_density,
        field_coefficients=np.zeros(4),
        beta=1.0,
        stacking_energy=0.0,
        persistence_length=10.0,
    )
    symmetric_coefficient = (
        0.5 * (plus.mean_length + minus.mean_length) / zero.mean_length - 1.0
    ) / field_amplitude**2

    assert symmetric_coefficient == pytest.approx(
        reference.mean_length_field_coefficient,
        rel=2e-4,
    )
    assert abs(plus.molecular_density_residual) < 2e-12
    assert abs(minus.molecular_density_residual) < 2e-12

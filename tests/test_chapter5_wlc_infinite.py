import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
    solve_chapter5_wlc_phase,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_infinite_isotropic_state,
    evaluate_chapter5_wlc_infinite_phase_residual,
    evaluate_chapter5_wlc_spectral_population,
    solve_chapter5_wlc_infinite_phase,
)


def _explicit_population(propagator, lambda_effective, beta, stacking_energy):
    lengths = propagator.lengths
    densities = np.exp(
        -beta * stacking_energy
        - lambda_effective * lengths
        + propagator.log_partition_factors
    )
    molecular_weights = lengths * densities
    return (
        float(np.sum(densities)),
        float(np.sum(molecular_weights)),
        float(np.dot(lengths, molecular_weights)),
        molecular_weights @ propagator.segment_odf_coefficients,
    )


def test_spectral_population_reproduces_explicit_long_sum_and_all_modes():
    basis = even_legendre_wlc_basis(12, 96)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.arange(1, 501, dtype=float),
        field_coefficients=np.array([-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]),
        persistence_length=10.0,
    )
    population = evaluate_chapter5_wlc_spectral_population(
        propagator=propagator,
        lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
    )
    explicit = _explicit_population(propagator, 2.0, 1.0, 0.3)

    assert population.aggregate_density == pytest.approx(explicit[0], rel=2e-14)
    assert population.molecular_density == pytest.approx(explicit[1], rel=2e-14)
    assert population.second_length_moment == pytest.approx(
        explicit[2], rel=2e-14
    )
    assert np.allclose(
        population.molecular_mode_densities,
        explicit[3],
        rtol=2e-13,
        atol=2e-13,
    )
    assert population.molecular_mode_densities[0] == pytest.approx(
        population.molecular_density,
        rel=2e-14,
    )
    assert np.allclose(
        population.total_segment_odf_coefficients,
        explicit[3] / explicit[1],
        rtol=2e-13,
        atol=2e-13,
    )


def test_spectral_tail_is_complete_population_minus_retained_lengths():
    basis = even_legendre_wlc_basis(12, 96)
    field = np.array([-1.0, 0.08, -0.015, 0.003, 0.0, 0.0])
    retained = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.arange(1, 21, dtype=float),
        field_coefficients=field,
        persistence_length=8.0,
    )
    full = evaluate_chapter5_wlc_spectral_population(
        retained, 1.8, 1.0, 0.4
    )
    tail = evaluate_chapter5_wlc_spectral_population(
        retained,
        1.8,
        1.0,
        0.4,
        minimum_length=21,
    )
    explicit = _explicit_population(retained, 1.8, 1.0, 0.4)

    assert tail.minimum_length == 21
    assert tail.aggregate_density == pytest.approx(
        full.aggregate_density - explicit[0], rel=2e-13, abs=2e-14
    )
    assert tail.molecular_density == pytest.approx(
        full.molecular_density - explicit[1], rel=2e-13, abs=2e-14
    )
    assert tail.second_length_moment == pytest.approx(
        full.second_length_moment - explicit[2], rel=2e-13, abs=2e-14
    )
    assert np.allclose(
        tail.molecular_mode_densities,
        full.molecular_mode_densities - explicit[3],
        rtol=2e-12,
        atol=2e-13,
    )


@pytest.mark.parametrize("minimum_length", [0, 1.5, np.nan])
def test_spectral_population_rejects_invalid_minimum_length(minimum_length):
    basis = even_legendre_wlc_basis(4, 48)
    propagator = evaluate_chapter5_wlc_propagator(
        basis, np.array([1.0]), np.zeros(2), 10.0
    )

    with pytest.raises((TypeError, ValueError), match="minimum_length"):
        evaluate_chapter5_wlc_spectral_population(
            propagator, 1.0, 1.0, 0.0, minimum_length=minimum_length
        )


@pytest.mark.parametrize(
    ("lambda_effective", "beta", "stacking_energy", "message"),
    [
        (0.0, 1.0, 0.0, "normalizable"),
        (1.0, 0.0, 0.0, "beta"),
        (1.0, 1.0, np.nan, "stacking_energy"),
    ],
)
def test_spectral_population_rejects_invalid_thermodynamic_controls(
    lambda_effective, beta, stacking_energy, message
):
    basis = even_legendre_wlc_basis(4, 48)
    propagator = evaluate_chapter5_wlc_propagator(
        basis, np.array([1.0]), np.zeros(2), 10.0
    )

    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_wlc_spectral_population(
            propagator,
            lambda_effective,
            beta,
            stacking_energy,
        )


def test_infinite_isotropic_state_matches_exact_geometric_distribution():
    basis = even_legendre_wlc_basis(12, 96)
    density = 2.0
    state = evaluate_chapter5_wlc_infinite_isotropic_state(
        basis=basis,
        molecular_density=density,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
    )
    prefactor = np.exp(-0.3)
    mean_length = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * density / prefactor))
    ratio = 1.0 - 1.0 / mean_length
    constant_field = 2.0 * 0.7 * density * basis.onsager_eigenvalues[0]

    assert state.geometric_ratio == pytest.approx(ratio, rel=2e-15)
    assert state.aggregate_density == pytest.approx(density / mean_length)
    assert state.mean_length == pytest.approx(mean_length)
    assert state.lambda_effective == pytest.approx(-np.log(ratio))
    assert state.physical_lambda == pytest.approx(-np.log(ratio) - constant_field)
    assert state.tail_exponent == pytest.approx(np.log(ratio))
    assert state.osmotic_pressure == pytest.approx(
        state.aggregate_density
        + 0.7 * density**2 * basis.onsager_eigenvalues[0]
    )


def test_infinite_unified_phase_closes_ordered_mass_and_field_equations():
    basis = even_legendre_wlc_basis(12, 96)
    root = solve_chapter5_wlc_infinite_phase(
        basis=basis,
        molecular_density=2.75,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-9
    assert root.result.state.total_order_parameter > 0.1
    assert root.result.state.spectral_population.tail_exponent < 0.0
    assert root.result.state.molecular_density == pytest.approx(2.75, rel=1e-10)
    assert root.result.state.osmotic_pressure > 0.0


def test_finite_root_infinite_mass_residual_is_exact_omitted_tail_fraction():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 21, dtype=float)
    finite = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=lengths,
        molecular_density=2.75,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )
    state = finite.result.state
    omitted = evaluate_chapter5_wlc_spectral_population(
        propagator=state.propagator,
        lambda_effective=finite.result.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        minimum_length=21,
    )
    infinite = evaluate_chapter5_wlc_infinite_phase_residual(
        basis=basis,
        molecular_density=2.75,
        field_coefficients=state.field_coefficients,
        lambda_effective=finite.result.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        maier_saupe_strength=0.4,
    )
    expected = (
        state.molecular_density + omitted.molecular_density - 2.75
    ) / 2.75

    assert finite.converged
    assert infinite.relative_mass_residual == pytest.approx(expected, abs=3e-13)
    assert infinite.relative_mass_residual > 0.0

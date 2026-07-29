from dataclasses import replace

import numpy as np
import pytest

import chromonic.chapter5_wlc_infinite as infinite_module
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
    solve_chapter5_wlc_phase,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_infinite_isotropic_state,
    evaluate_chapter5_wlc_infinite_phase_residual,
    evaluate_chapter5_wlc_spectral_population,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
    solve_chapter5_wlc_infinite_phase,
    solve_chapter5_wlc_infinite_coexistence,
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


def test_high_modal_tensor_transforms_are_warning_clean():
    basis = even_legendre_wlc_basis(62, 192)
    field = np.zeros(len(basis.degrees) - 1, dtype=float)
    field[:4] = (-1.2, 0.1, -0.02, 0.004)

    with np.errstate(all="raise"):
        propagator = evaluate_chapter5_wlc_propagator(
            basis=basis,
            lengths=np.array([1.0]),
            field_coefficients=field,
            persistence_length=300.0,
        )
        population = evaluate_chapter5_wlc_spectral_population(
            propagator=propagator,
            lambda_effective=2.5,
            beta=1.0,
            stacking_energy=0.0,
        )

    assert np.all(np.isfinite(propagator.segment_odf_coefficients))
    assert np.all(np.isfinite(population.molecular_mode_densities))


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


def test_spectral_second_moment_is_stable_for_large_tail_origin():
    exponent = np.array([-1e-12])
    minimum_length = 10**12
    _, _, second = spectral_geometric_moments(exponent, minimum_length)
    high_exponent = np.longdouble("-1e-12")
    ratio = np.exp(high_exponent)
    denominator = -np.expm1(high_exponent)
    expected = np.exp(np.longdouble(minimum_length) * high_exponent) * (
        np.longdouble(minimum_length) ** 2 / denominator
        + 2.0 * np.longdouble(minimum_length) * ratio / denominator**2
        + ratio * (1.0 + ratio) / denominator**3
    )

    assert second[0] > 0.0
    assert second[0] == pytest.approx(float(expected), rel=2e-14)


def test_public_spectral_moments_match_the_explicit_geometric_tail():
    exponents = np.array([-0.35, -0.8])
    minimum_length = 3
    counts, masses, second = spectral_geometric_moments(
        exponents,
        minimum_length,
    )
    lengths = np.arange(minimum_length, 1000, dtype=float)
    weights = np.exp(lengths[:, None] * exponents)

    assert np.allclose(counts, np.sum(weights, axis=0), rtol=2e-14)
    assert np.allclose(
        masses,
        np.sum(lengths[:, None] * weights, axis=0),
        rtol=2e-14,
    )
    assert np.allclose(
        second,
        np.sum(lengths[:, None] ** 2 * weights, axis=0),
        rtol=2e-14,
    )


def test_public_spectral_divided_difference_uses_quotient_away_from_gap():
    exponents = np.array([-0.35, -0.8])
    counts, _, _ = spectral_geometric_moments(exponents, 3)
    divided = spectral_geometric_divided_difference(exponents, 3)
    expected = (counts[0] - counts[1]) / (exponents[0] - exponents[1])

    assert divided[0, 1] == pytest.approx(expected, rel=2e-15)
    assert divided[1, 0] == pytest.approx(expected, rel=2e-15)


def test_public_spectral_divided_difference_uses_mass_at_coincident_gap():
    exponents = np.array([-0.35, -0.35])
    _, masses, _ = spectral_geometric_moments(exponents, 3)
    divided = spectral_geometric_divided_difference(exponents, 3)

    assert np.allclose(np.diag(divided), masses, rtol=2e-15)
    assert divided[0, 1] == pytest.approx(masses[0], rel=2e-15)


def test_public_spectral_divided_difference_uses_midpoint_mass_at_near_gap():
    epsilon = np.finfo(float).eps
    x = -0.35
    y = x + 0.5 * np.sqrt(epsilon) * max(min(abs(x), abs(x)), np.finfo(float).tiny)
    exponents = np.array([x, y])
    midpoint = np.array([0.5 * (x + y)])
    _, midpoint_mass, _ = spectral_geometric_moments(midpoint, 3)
    divided = spectral_geometric_divided_difference(exponents, 3)

    assert abs(x - y) <= np.sqrt(epsilon) * max(
        min(abs(x), abs(y)),
        np.finfo(float).tiny,
    )
    assert divided[0, 1] == pytest.approx(midpoint_mass[0], rel=2e-15)
    assert divided[1, 0] == pytest.approx(midpoint_mass[0], rel=2e-15)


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
    assert root.result.state.osmotic_pressure == pytest.approx(
        -root.result.physical_lambda * 2.75
        - root.result.state.free_energy_density,
        rel=2e-10,
    )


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


def _finite_coexistence_seed(basis, length_cutoff, strength):
    return solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, length_cutoff + 1, dtype=float),
        initial_isotropic_molecular_density=2.5,
        initial_nematic_molecular_density=3.2,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004] + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=96,
        maier_saupe_strength=strength,
    )


@pytest.fixture(scope="module")
def infinite_parent_root():
    basis = even_legendre_wlc_basis(12, 96)
    finite = _finite_coexistence_seed(basis, 40, 0.4)
    finite_nematic = finite.result.nematic.result
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=finite_nematic.state.field_coefficients,
        initial_lambda_effective=finite_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        maier_saupe_strength=0.4,
    )
    assert root.converged
    return root


@pytest.mark.parametrize(
    ("parent_position", "expected_nematic_fraction"),
    [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)],
)
def test_infinite_parent_state_closes_exact_molecular_lever_rule(
    infinite_parent_root,
    parent_position,
    expected_nematic_fraction,
):
    evaluator = getattr(
        infinite_module,
        "evaluate_chapter5_wlc_infinite_parent_state",
        None,
    )
    assert callable(evaluator), "exact-in-length parent-state evaluator is missing"
    result = infinite_parent_root.result
    rho_i = result.isotropic_molecular_density
    rho_n = result.nematic_molecular_density
    parent_density = rho_i + parent_position * (rho_n - rho_i)

    parent = evaluator(infinite_parent_root, parent_density)

    assert parent.parent_molecular_density == pytest.approx(parent_density)
    assert parent.nematic_fraction == pytest.approx(expected_nematic_fraction)
    assert parent.isotropic_fraction + parent.nematic_fraction == pytest.approx(1.0)
    assert parent.reconstructed_parent_molecular_density == pytest.approx(
        parent_density
    )
    assert parent.lever_residual == pytest.approx(0.0, abs=2e-15)
    assert parent.inside_coexistence_tie_line
    assert parent.closed


def test_infinite_parent_state_rejects_unphysical_parent_or_open_root(
    infinite_parent_root,
):
    evaluator = getattr(
        infinite_module,
        "evaluate_chapter5_wlc_infinite_parent_state",
        None,
    )
    assert callable(evaluator), "exact-in-length parent-state evaluator is missing"
    rho_i = infinite_parent_root.result.isotropic_molecular_density
    rho_n = infinite_parent_root.result.nematic_molecular_density

    with pytest.raises(ValueError, match="outside"):
        evaluator(infinite_parent_root, rho_i - 0.1 * (rho_n - rho_i))
    with pytest.raises(ValueError, match="converged"):
        evaluator(
            replace(infinite_parent_root, converged=False),
            0.5 * (rho_i + rho_n),
        )


def test_infinite_parent_residual_is_the_monolithic_block_system(
    infinite_parent_root,
):
    evaluator = getattr(
        infinite_module,
        "evaluate_chapter5_wlc_infinite_parent_residual",
        None,
    )
    assert callable(evaluator), "unified parent residual evaluator is missing"
    coexistence = infinite_parent_root.result
    rho_i = coexistence.isotropic_molecular_density
    rho_n = coexistence.nematic_molecular_density
    parent_density = 0.25 * rho_i + 0.75 * rho_n

    residual = evaluator(
        infinite_parent_root,
        parent_molecular_density=parent_density,
        nematic_fraction=0.75,
    )
    expected_prefix = np.concatenate(
        [
            coexistence.nematic.result.residual_vector,
            coexistence.residual_vector,
        ]
    )

    assert residual.closed
    assert residual.block_triangular_reduction_closed
    assert residual.phase_fraction_jacobian == pytest.approx(rho_n - rho_i)
    assert residual.phase_fraction_jacobian > 0.0
    assert residual.residual_vector[:-1] == pytest.approx(expected_prefix)
    assert residual.residual_vector[-1] == pytest.approx(0.0, abs=2e-15)
    assert residual.parent_state.nematic_fraction == pytest.approx(0.75)


def test_infinite_parent_residual_fails_closed_for_wrong_phase_fraction(
    infinite_parent_root,
):
    evaluator = getattr(
        infinite_module,
        "evaluate_chapter5_wlc_infinite_parent_residual",
        None,
    )
    assert callable(evaluator), "unified parent residual evaluator is missing"
    coexistence = infinite_parent_root.result
    rho_i = coexistence.isotropic_molecular_density
    rho_n = coexistence.nematic_molecular_density
    parent_density = 0.25 * rho_i + 0.75 * rho_n

    residual = evaluator(
        infinite_parent_root,
        parent_molecular_density=parent_density,
        nematic_fraction=0.5,
    )

    assert not residual.closed
    assert residual.block_triangular_reduction_closed
    assert residual.lever_residual == pytest.approx(
        -0.25 * (rho_n - rho_i)
    )
    assert residual.max_abs_residual >= abs(residual.lever_residual)


@pytest.mark.parametrize("strength", [0.0, 0.1, 0.2, 0.4])
def test_infinite_wlc_coexistence_closes_ordered_normalizable_binodal(strength):
    basis = even_legendre_wlc_basis(12, 96)
    finite = _finite_coexistence_seed(basis, 40, strength)
    finite_nematic = finite.result.nematic.result
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=finite_nematic.state.field_coefficients,
        initial_lambda_effective=finite_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        maier_saupe_strength=strength,
    )
    result = root.result

    assert finite.converged and root.converged
    assert result.max_abs_residual < 2e-8
    assert result.isotropic_molecular_density < result.nematic_molecular_density
    assert result.nematic.result.state.total_order_parameter > 0.1
    assert result.isotropic.tail_exponent < 0.0
    assert (
        result.nematic.result.state.spectral_population.tail_exponent < 0.0
    )
    assert abs(result.multiplier_residual) < 2e-8
    assert abs(result.pressure_residual) < 2e-8


def test_finite_cutoff_sequence_approaches_infinite_wlc_binodal():
    basis = even_legendre_wlc_basis(12, 96)
    finite_roots = [
        _finite_coexistence_seed(basis, cutoff, 0.4)
        for cutoff in (10, 20, 40)
    ]
    last = finite_roots[-1].result
    finite_nematic = last.nematic.result
    infinite = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=last.isotropic_molecular_density,
        initial_nematic_molecular_density=last.nematic_molecular_density,
        initial_field_coefficients=finite_nematic.state.field_coefficients,
        initial_lambda_effective=finite_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        maier_saupe_strength=0.4,
    )
    target = infinite.result
    density_errors = np.array(
        [
            abs(root.result.nematic_molecular_density - target.nematic_molecular_density)
            for root in finite_roots
        ]
    )
    omitted = evaluate_chapter5_wlc_spectral_population(
        propagator=finite_nematic.state.propagator,
        lambda_effective=finite_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        minimum_length=41,
    )

    assert infinite.converged
    assert np.all(np.diff(density_errors) < 0.0)
    assert density_errors[-1] / target.nematic_molecular_density < 5e-4
    assert omitted.molecular_density / last.nematic_molecular_density < 5e-4
    assert omitted.molecular_density / last.nematic_molecular_density > 0.0


def test_high_density_seed_selects_low_density_isotropic_to_nematic_crossing():
    basis = even_legendre_wlc_basis(12, 96)
    finite = _finite_coexistence_seed(basis, 40, 0.4)
    seed = finite.result.nematic.result
    low = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=finite.result.isotropic_molecular_density,
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=seed.state.field_coefficients,
        initial_lambda_effective=seed.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        density_step=0.05,
        maier_saupe_strength=0.4,
    )
    high_phase = low.result.nematic
    for density in np.geomspace(
        low.result.nematic_molecular_density,
        10.0,
        24,
    )[1:]:
        phase = high_phase.result
        high_phase = solve_chapter5_wlc_infinite_phase(
            basis=basis,
            molecular_density=float(density),
            initial_field_coefficients=phase.state.field_coefficients,
            initial_lambda_effective=phase.lambda_effective,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            persistence_length=10.0,
            tolerance=1e-10,
            max_iterations=80,
            maier_saupe_strength=0.4,
        )
        assert high_phase.converged
    high_seeded = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=1.7,
        initial_nematic_molecular_density=10.0,
        initial_field_coefficients=high_phase.result.state.field_coefficients,
        initial_lambda_effective=high_phase.result.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-10,
        coexistence_tolerance=2e-8,
        phase_max_iterations=80,
        coexistence_max_iterations=80,
        density_step=0.05,
        maier_saupe_strength=0.4,
    )

    assert high_phase.converged and low.converged and high_seeded.converged
    assert high_seeded.result.nematic_molecular_density == pytest.approx(
        low.result.nematic_molecular_density,
        rel=2e-6,
    )
    assert high_seeded.transition_direction == "isotropic_to_nematic"
    assert high_seeded.candidate_root_count >= 2
    assert "nematic_to_isotropic" in high_seeded.candidate_transition_directions
    assert "isotropic_to_nematic" in high_seeded.candidate_transition_directions

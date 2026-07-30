from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter5_semiflexible import (
    GAUSSIAN_PAIR_COEFFICIENT,
    chapter5_gaussian_semiflexible_nematic_fraction,
    classify_chapter5_gaussian_validity,
    diagnose_chapter5_gaussian_semiflexible_cutoff,
    diagnose_chapter5_gaussian_semiflexible_tail,
    evaluate_chapter5_gaussian_semiflexible_coexistence_point,
    evaluate_chapter5_gaussian_semiflexible_residual,
    evaluate_chapter5_gaussian_semiflexible_free_energy,
    gaussian_odf_on_grid,
    scan_chapter5_gaussian_semiflexible_persistence,
    solve_chapter5_gaussian_semiflexible_coexistence,
    solve_chapter5_gaussian_semiflexible_phase,
)
from chromonic.chapter5_semiflexible import (
    _solve_gaussian_isotropic_density_for_beta_lambda,
)
from chromonic.odf import (
    axisymmetric_grid,
    nematic_order_parameter,
    onsager_kernel_matrix,
    orientational_entropy,
)


@pytest.mark.parametrize("alpha", [20.0, 50.0, 100.0])
def test_gaussian_entropy_and_order_match_strong_order_asymptotics(alpha):
    grid = axisymmetric_grid(256)
    distribution = gaussian_odf_on_grid(grid, alpha)

    assert orientational_entropy(grid, distribution) == pytest.approx(
        np.log(alpha) - 1.0,
        rel=0.04,
    )
    assert nematic_order_parameter(grid, distribution) == pytest.approx(
        1.0 - 3.0 / alpha,
        rel=0.04,
    )


def test_gaussian_pair_average_matches_direct_onsager_kernel():
    grid = axisymmetric_grid(192)
    kernel = onsager_kernel_matrix(grid, azimuth_points=384)
    alpha_l = 40.0
    alpha_m = 75.0
    distribution_l = gaussian_odf_on_grid(grid, alpha_l)
    distribution_m = gaussian_odf_on_grid(grid, alpha_m)
    kernel_action = np.einsum(
        "ij,j->i",
        kernel,
        distribution_m,
        optimize=False,
    )
    direct = np.dot(grid.weights * distribution_l, kernel_action)
    asymptotic = np.sqrt(np.pi / 2.0) * np.sqrt(
        1.0 / alpha_l + 1.0 / alpha_m
    )

    assert direct == pytest.approx(asymptotic, rel=0.05)


def test_semiflexible_chemical_potentials_are_free_energy_derivatives():
    lengths = np.arange(1, 4, dtype=float)
    aggregate_densities = np.array([0.18, 0.07, 0.025])
    alignment_parameters = np.array([18.0, 24.0, 31.0])
    state = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        alignment_parameters=alignment_parameters,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.12,
        persistence_length=8.0,
    )

    numerical = np.empty_like(aggregate_densities)
    for index in range(len(aggregate_densities)):
        step = 1e-6 * aggregate_densities[index]
        shifted = aggregate_densities.copy()
        shifted[index] += step
        plus = evaluate_chapter5_gaussian_semiflexible_free_energy(
            lengths=lengths,
            aggregate_densities=shifted,
            alignment_parameters=alignment_parameters,
            beta=1.0,
            stacking_energy=0.7,
            excluded_volume_scale=0.12,
            persistence_length=8.0,
        )
        numerical[index] = (
            plus.free_energy_density - state.free_energy_density
        ) / step

    assert np.allclose(
        numerical,
        state.aggregate_chemical_potentials,
        rtol=2e-5,
    )
    assert state.osmotic_pressure == pytest.approx(
        np.dot(aggregate_densities, state.aggregate_chemical_potentials)
        - state.free_energy_density,
        rel=1e-12,
    )


def test_alignment_residual_is_the_free_energy_alpha_derivative():
    lengths = np.arange(1, 4, dtype=float)
    aggregate_densities = np.array([0.18, 0.07, 0.025])
    alignment_parameters = np.array([18.0, 24.0, 31.0])
    state = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        alignment_parameters=alignment_parameters,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.12,
        persistence_length=8.0,
    )

    numerical = np.empty_like(alignment_parameters)
    for index in range(len(alignment_parameters)):
        step = 1e-5 * alignment_parameters[index]
        plus_parameters = alignment_parameters.copy()
        minus_parameters = alignment_parameters.copy()
        plus_parameters[index] += step
        minus_parameters[index] -= step
        plus = evaluate_chapter5_gaussian_semiflexible_free_energy(
            lengths,
            aggregate_densities,
            plus_parameters,
            1.0,
            0.7,
            0.12,
            8.0,
        )
        minus = evaluate_chapter5_gaussian_semiflexible_free_energy(
            lengths,
            aggregate_densities,
            minus_parameters,
            1.0,
            0.7,
            0.12,
            8.0,
        )
        numerical[index] = (
            plus.free_energy_density - minus.free_energy_density
        ) / (2.0 * step)

    expected = (
        aggregate_densities
        * state.alignment_residuals
        / alignment_parameters**1.5
    )
    assert np.allclose(numerical, expected, rtol=2e-5, atol=1e-10)


def test_flexibility_term_vanishes_in_rigid_gaussian_limit():
    lengths = np.arange(1, 4, dtype=float)
    aggregate_densities = np.array([0.18, 0.07, 0.025])
    alignment_parameters = np.array([18.0, 24.0, 31.0])
    finite = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths,
        aggregate_densities,
        alignment_parameters,
        1.0,
        0.7,
        0.12,
        20.0,
    )
    rigid = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths,
        aggregate_densities,
        alignment_parameters,
        1.0,
        0.7,
        0.12,
        np.inf,
    )

    assert rigid.flexibility_free_energy_density == 0.0
    assert finite.free_energy_density - rigid.free_energy_density == pytest.approx(
        finite.flexibility_free_energy_density,
    )


def test_semiflexible_residual_assembles_reaction_alignment_and_mass_blocks():
    lengths = np.arange(1, 4, dtype=float)
    aggregate_densities = np.array([0.25, 0.20, 0.45])
    alignment_parameters = np.array([12.0, 18.0, 25.0])
    state = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths,
        aggregate_densities,
        alignment_parameters,
        1.0,
        0.0,
        1.0,
        10.0,
    )
    beta_lambda_1 = -state.aggregate_chemical_potentials[0]

    residual = evaluate_chapter5_gaussian_semiflexible_residual(
        lengths=lengths,
        molecular_density=2.0,
        log_aggregate_densities=np.log(aggregate_densities),
        log_alignment_parameters=np.log(alignment_parameters),
        beta_lambda_1=beta_lambda_1,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )

    expected_reaction = (
        state.aggregate_chemical_potentials + beta_lambda_1 * lengths
    )
    expected_alignment = state.alignment_residuals / np.sqrt(
        alignment_parameters
    )
    expected_mass = (state.molecular_density - 2.0) / 2.0
    expected_vector = np.concatenate(
        [expected_reaction, expected_alignment, [expected_mass]]
    )

    assert np.allclose(residual.reaction_residuals, expected_reaction)
    assert np.allclose(
        residual.scaled_alignment_residuals,
        expected_alignment,
    )
    assert residual.molecular_density_residual == pytest.approx(expected_mass)
    assert np.allclose(residual.residual_vector, expected_vector)
    assert residual.max_abs_residual == pytest.approx(
        np.max(np.abs(expected_vector))
    )


def test_semiflexible_phase_root_closes_mass_reaction_and_alignment():
    root = solve_chapter5_gaussian_semiflexible_phase(
        lengths=np.arange(1, 4, dtype=float),
        molecular_density=2.0,
        initial_log_aggregate_densities=np.log([0.25, 0.20, 0.45]),
        initial_log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-9,
        max_iterations=60,
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-8
    assert np.all(root.result.state.aggregate_densities > 0.0)
    assert np.all(root.result.state.alignment_parameters > 0.0)
    assert root.result.state.order_parameters.max() > 0.0


def test_semiflexible_residual_rejects_excluded_density_overflow():
    with pytest.raises(ValueError, match="safe exponential range"):
        evaluate_chapter5_gaussian_semiflexible_residual(
            lengths=np.arange(1, 4, dtype=float),
            molecular_density=2.0,
            log_aggregate_densities=np.array([1000.0, 0.0, 0.0]),
            log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
            beta_lambda_1=-2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )


@pytest.mark.parametrize(
    ("lengths", "log_densities", "persistence_length", "message"),
    [
        (
            np.array([1.0, 2.0, 3.0]),
            np.log([0.2, 0.3]),
            10.0,
            "must match lengths",
        ),
        (
            np.array([1.0, 3.0, 2.0]),
            np.log([0.2, 0.3, 0.4]),
            10.0,
            "strictly increasing",
        ),
        (
            np.array([1.0, 2.0, 3.0]),
            np.log([0.2, 0.3, 0.4]),
            0.0,
            "positive or infinity",
        ),
    ],
)
def test_semiflexible_residual_rejects_invalid_inputs(
    lengths,
    log_densities,
    persistence_length,
    message,
):
    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_gaussian_semiflexible_residual(
            lengths=lengths,
            molecular_density=2.0,
            log_aggregate_densities=log_densities,
            log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
            beta_lambda_1=-2.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )


@pytest.mark.parametrize(
    ("alignment_parameters", "expected_minimum", "expected_status"),
    [
        (
            np.array([10.0, 11.0, 12.0]),
            10.0,
            "gaussian_strong_order_valid",
        ),
        (
            np.array([3.0, 4.0, 5.0]),
            3.0,
            "gaussian_marginal_requires_wlc_check",
        ),
        (
            np.array([2.999, 20.0, 20.0]),
            2.999,
            "gaussian_invalid_requires_wlc_scft",
        ),
    ],
)
def test_gaussian_validity_classifies_significant_support_boundaries(
    alignment_parameters,
    expected_minimum,
    expected_status,
):
    minimum, status = classify_chapter5_gaussian_validity(
        aggregate_densities=np.ones(3),
        lengths=np.arange(1, 4, dtype=float),
        alignment_parameters=alignment_parameters,
    )

    assert minimum == pytest.approx(expected_minimum)
    assert status == expected_status


def test_gaussian_validity_ignores_negligible_molecular_weight():
    minimum, status = classify_chapter5_gaussian_validity(
        aggregate_densities=np.array([0.5, 0.25, 1e-8]),
        lengths=np.arange(1, 4, dtype=float),
        alignment_parameters=np.array([10.0, 12.0, 0.2]),
        molecular_weight_threshold=1e-4,
    )

    assert minimum == 10.0
    assert status == "gaussian_strong_order_valid"


def _semiflexible_l3_phase_root():
    return solve_chapter5_gaussian_semiflexible_phase(
        lengths=np.arange(1, 4, dtype=float),
        molecular_density=2.0,
        initial_log_aggregate_densities=np.log([0.25, 0.20, 0.45]),
        initial_log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
    )


def test_semiflexible_tail_solves_alpha_infinity_and_uses_full_exponent():
    root = _semiflexible_l3_phase_root()
    diagnostic = diagnose_chapter5_gaussian_semiflexible_tail(
        root=root,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    state = root.result.state
    molecular_densities = state.lengths * state.aggregate_densities
    alpha_infinity = diagnostic.alpha_infinity
    left = alpha_infinity**1.5 / 40.0
    right = GAUSSIAN_PAIR_COEFFICIENT * np.dot(
        molecular_densities,
        (1.0 + alpha_infinity / state.alignment_parameters) ** -0.5,
    )
    expected_tau = (
        -root.result.beta_lambda_1
        - alpha_infinity / 40.0
        - 2.0
        * GAUSSIAN_PAIR_COEFFICIENT
        * np.dot(
            molecular_densities,
            np.sqrt(
                1.0 / alpha_infinity
                + 1.0 / state.alignment_parameters
            ),
        )
    )

    assert left == pytest.approx(right, rel=1e-11, abs=1e-12)
    assert diagnostic.tail_exponent == pytest.approx(expected_tau, rel=1e-12)
    assert diagnostic.normalizable == bool(expected_tau < 0.0)
    assert diagnostic.terminal_molecular_weight == pytest.approx(
        state.terminal_molecular_weight
    )


@pytest.mark.parametrize(
    ("beta_lambda_1", "normalizable", "status"),
    [
        (100.0, True, "gaussian_tail_normalizable"),
        (-100.0, False, "gaussian_tail_non_normalizable"),
    ],
)
def test_semiflexible_tail_classifies_both_exponent_signs(
    beta_lambda_1,
    normalizable,
    status,
):
    root = _semiflexible_l3_phase_root()
    manufactured_result = replace(
        root.result,
        beta_lambda_1=beta_lambda_1,
    )
    diagnostic = diagnose_chapter5_gaussian_semiflexible_tail(
        root=replace(root, result=manufactured_result),
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )

    assert diagnostic.normalizable is normalizable
    assert diagnostic.tail_status == status


def test_rigid_gaussian_tail_is_reported_as_undefined():
    root = _semiflexible_l3_phase_root()
    diagnostic = diagnose_chapter5_gaussian_semiflexible_tail(
        root=root,
        excluded_volume_scale=1.0,
        persistence_length=np.inf,
    )

    assert np.isnan(diagnostic.alpha_infinity)
    assert np.isnan(diagnostic.tail_exponent)
    assert not diagnostic.normalizable
    assert diagnostic.tail_status == "gaussian_rigid_tail_undefined"


def test_semiflexible_coexistence_point_eliminates_isotropic_multiplier():
    point = evaluate_chapter5_gaussian_semiflexible_coexistence_point(
        grid=axisymmetric_grid(24),
        lengths=np.arange(1, 4, dtype=float),
        nematic_molecular_density=2.0,
        initial_isotropic_molecular_density=1.0,
        initial_log_nematic_densities=np.log([0.25, 0.20, 0.45]),
        initial_log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-9,
        phase_max_iterations=60,
        finite_difference_step=1e-5,
        azimuth_points=64,
    )

    assert point.nematic.converged
    assert point.isotropic_molecular_density > 0.0
    assert abs(point.multiplier_residual) < 1e-10
    assert np.isfinite(point.pressure_residual)


def test_semiflexible_coexistence_closes_nontrivial_ordered_root():
    root = solve_chapter5_gaussian_semiflexible_coexistence(
        grid=axisymmetric_grid(24),
        lengths=np.arange(1, 4, dtype=float),
        initial_isotropic_molecular_density=3.0,
        initial_nematic_molecular_density=4.0,
        initial_log_nematic_densities=np.log([0.25, 0.20, 0.45]),
        initial_log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-9,
        coexistence_tolerance=1e-7,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
        azimuth_points=64,
    )

    assert root.converged
    assert (
        root.result.isotropic_molecular_density
        < root.result.nematic_molecular_density
    )
    assert abs(root.result.multiplier_residual) < 1e-7
    assert abs(root.result.pressure_residual) < 1e-7
    assert root.result.nematic.result.state.order_parameters.max() > 0.1
    assert root.result.nematic.result.max_abs_residual < 1e-8
    assert root.status == "gaussian_tail_non_normalizable"


def test_semiflexible_coexistence_uses_one_component_molecular_lever_rule():
    root = solve_chapter5_gaussian_semiflexible_coexistence(
        grid=axisymmetric_grid(24),
        lengths=np.arange(1, 4, dtype=float),
        initial_isotropic_molecular_density=3.0,
        initial_nematic_molecular_density=4.0,
        initial_log_nematic_densities=np.log([0.25, 0.20, 0.45]),
        initial_log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-9,
        coexistence_tolerance=1e-7,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
        azimuth_points=64,
    )
    rho_i = root.result.isotropic_molecular_density
    rho_n = root.result.nematic_molecular_density

    assert chapter5_gaussian_semiflexible_nematic_fraction(root, rho_i) == 0.0
    assert chapter5_gaussian_semiflexible_nematic_fraction(root, rho_n) == 1.0
    assert chapter5_gaussian_semiflexible_nematic_fraction(
        root,
        0.5 * (rho_i + rho_n),
    ) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="outside"):
        chapter5_gaussian_semiflexible_nematic_fraction(root, 0.9 * rho_i)


def test_semiflexible_cutoff_continuation_preserves_ordered_roots():
    points = diagnose_chapter5_gaussian_semiflexible_cutoff(
        persistence_length=10.0,
        length_cutoffs=(3, 4),
        grid_points=24,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=3.0,
        initial_nematic_molecular_density=4.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=1e-6,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
    )

    assert tuple(point.length_cutoff for point in points) == (3, 4)
    for point in points:
        assert point.root.converged
        assert point.root.result.nematic.result.state.order_parameters.max() > 0.1
        assert point.isotropic_mean_length > 0.0
        assert point.nematic_mean_length > 0.0
        assert np.isfinite(point.root.result.tail.tail_exponent)
        assert 0.0 < point.terminal_molecular_weight < 1.0


def test_semiflexible_persistence_scan_does_not_overclaim_short_cutoff_path():
    scan = scan_chapter5_gaussian_semiflexible_persistence(
        persistence_lengths=(10.0,),
        length_cutoffs=(3, 4),
        grid_points=24,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=3.0,
        initial_nematic_molecular_density=4.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=1e-6,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
    )

    assert scan.persistence_lengths == (10.0,)
    assert scan.length_cutoffs == (3, 4)
    assert len(scan.points) == 2
    assert not scan.converged
    assert scan.status == "gaussian_cutoff_not_converged"


def test_isotropic_multiplier_elimination_avoids_long_cutoff_underflow():
    state = _solve_gaussian_isotropic_density_for_beta_lambda(
        grid=axisymmetric_grid(24),
        length_cutoff=40,
        target_beta_lambda_1=-3.0,
        initial_molecular_density=2.5,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        azimuth_points=64,
    )

    assert state.functional.molecular_density > 0.0
    assert state.beta_lambda_1 == pytest.approx(-3.0, abs=1e-10)

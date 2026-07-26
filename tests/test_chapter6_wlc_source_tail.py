from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from scripts import check_chapter6_wlc_source_tail as source_checker
from chromonic import chapter6_wlc_source_tail
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
    evaluate_chapter6_axisymmetric_second_moment_marginal,
    evaluate_chapter6_projected_generator_isolation,
    evaluate_chapter6_wlc_source_lift_diagnostic,
)


@pytest.fixture(scope="module")
def degree_twelve_axisymmetric_root():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[-1]
    axisymmetric, _, _ = raw_checker._solve_authoritative_source(config)
    return axisymmetric.result.nematic


def test_axisymmetric_source_tail_matches_independent_exact_sums() -> None:
    maximum_degree = 12
    molecular_density = 2.75
    excluded_scale = 0.7
    terminal_degree = 200
    result = chapter6_axisymmetric_source_tail_bound(
        maximum_degree=maximum_degree,
        molecular_density=molecular_density,
        angular_excluded_scale=excluded_scale,
        summation_terminal_degree=terminal_degree,
    )

    degrees = np.arange(maximum_degree + 2, terminal_degree + 1, 2)
    eigenvalues = np.array(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ]
    )
    terminal_index = terminal_degree // 2
    linf_remainder = 1.0 / (2.0 * terminal_index) + 1.0 / (
        16.0 * terminal_index**2
    )
    l2_squared_remainder = 1.0 / (64.0 * terminal_index**4) + 1.0 / (
        320.0 * terminal_index**5
    )
    prefactor = 2.0 * excluded_scale * molecular_density
    exact_linf_partial = float(np.sum((2.0 * degrees + 1.0) * -eigenvalues))
    exact_l2_squared_partial = float(
        np.sum((2.0 * degrees + 1.0) * eigenvalues**2)
    )
    envelope_linf_partial = float(
        np.sum((2.0 * degrees + 1.0) / degrees.astype(float) ** 3)
    )
    envelope_l2_squared_partial = float(
        np.sum((2.0 * degrees + 1.0) / degrees.astype(float) ** 6)
    )

    assert np.array_equal(result.summed_degrees, degrees)
    assert np.allclose(result.onsager_eigenvalues, eigenvalues, rtol=0, atol=0)
    assert result.exact_linf_partial_sum == pytest.approx(exact_linf_partial)
    assert result.exact_l2_squared_partial_sum == pytest.approx(
        exact_l2_squared_partial
    )
    assert result.linf_remainder_bound == pytest.approx(linf_remainder)
    assert result.l2_squared_remainder_bound == pytest.approx(
        l2_squared_remainder
    )
    assert result.field_linf_tail_bound == pytest.approx(
        prefactor * (exact_linf_partial + linf_remainder)
    )
    assert result.field_l2_tail_bound == pytest.approx(
        prefactor
        * math.sqrt(exact_l2_squared_partial + l2_squared_remainder)
    )
    assert result.inverse_cube_linf_tail_bound == pytest.approx(
        prefactor * (envelope_linf_partial + linf_remainder)
    )
    assert result.inverse_cube_l2_tail_bound == pytest.approx(
        prefactor
        * math.sqrt(envelope_l2_squared_partial + l2_squared_remainder)
    )
    assert result.closed
    assert result.status == "chapter6_axisymmetric_source_tail_bound_closed"


def test_axisymmetric_source_tail_records_first_omitted_coefficient() -> None:
    result = chapter6_axisymmetric_source_tail_bound(
        maximum_degree=20,
        molecular_density=1.8,
        angular_excluded_scale=0.6,
        summation_terminal_degree=400,
    )
    degree = 22
    expected = (
        2.0
        * 0.6
        * 1.8
        * -chapter6_onsager_even_eigenvalue_closed_form(degree)
        * math.sqrt(2.0 * degree + 1.0)
    )

    assert result.next_even_degree == degree
    assert result.first_omitted_coefficient_bound == pytest.approx(expected)
    assert result.exact_linf_partial_sum <= result.envelope_linf_partial_sum
    assert (
        result.exact_l2_squared_partial_sum
        <= result.envelope_l2_squared_partial_sum
    )
    assert not result.summed_degrees.flags.writeable
    assert not result.onsager_eigenvalues.flags.writeable


def test_axisymmetric_source_tail_decreases_with_cutoff() -> None:
    bounds = [
        chapter6_axisymmetric_source_tail_bound(
            maximum_degree=degree,
            molecular_density=2.75,
            angular_excluded_scale=0.7,
            summation_terminal_degree=400,
        )
        for degree in (8, 12, 20)
    ]

    assert bounds[0].field_linf_tail_bound > bounds[1].field_linf_tail_bound
    assert bounds[1].field_linf_tail_bound > bounds[2].field_linf_tail_bound
    assert bounds[0].field_l2_tail_bound > bounds[1].field_l2_tail_bound
    assert bounds[1].field_l2_tail_bound > bounds[2].field_l2_tail_bound


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"maximum_degree": True}, TypeError),
        ({"maximum_degree": 3}, ValueError),
        ({"molecular_density": False}, TypeError),
        ({"molecular_density": 0.0}, ValueError),
        ({"angular_excluded_scale": True}, TypeError),
        ({"angular_excluded_scale": -0.1}, ValueError),
        ({"summation_terminal_degree": False}, TypeError),
        ({"summation_terminal_degree": 201}, ValueError),
        ({"summation_terminal_degree": 12}, ValueError),
    ],
)
def test_axisymmetric_source_tail_rejects_invalid_inputs(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "maximum_degree": 12,
        "molecular_density": 2.75,
        "angular_excluded_scale": 0.7,
        "summation_terminal_degree": 200,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        chapter6_axisymmetric_source_tail_bound(**arguments)


def test_projected_generator_zero_field_matches_exact_block_spectrum() -> None:
    maximum_degree = 20
    persistence_length = 10.0
    lambda_effective = 0.5
    result = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=maximum_degree,
        field_coefficients=np.zeros(maximum_degree // 2),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=persistence_length,
        lambda_effective=lambda_effective,
        summation_terminal_degree=400,
    )
    expected_degrees = np.arange(0, maximum_degree + 1, 2)
    expected_eigenvalues = np.sort(
        -expected_degrees * (expected_degrees + 1.0)
        / (2.0 * persistence_length)
    )
    source_tail = chapter6_axisymmetric_source_tail_bound(
        maximum_degree,
        1.0,
        0.5,
        400,
    )
    uncertainty = source_tail.field_linf_tail_bound

    assert np.array_equal(result.projected_degrees, expected_degrees)
    assert np.allclose(
        result.projected_generator_eigenvalues,
        expected_eigenvalues,
    )
    assert result.projected_field_linf_bound == 0.0
    assert result.cross_block_operator_norm == 0.0
    assert result.ritz_residual_norm == 0.0
    assert result.temple_eigenvalue_correction == 0.0
    assert result.projected_top_eigenvalue == 0.0
    assert result.projected_second_eigenvalue == pytest.approx(-0.3)
    assert result.high_block_upper_bound == pytest.approx(-25.3)
    assert result.nonprincipal_spectrum_upper_bound == pytest.approx(-0.3)
    assert result.projected_isolation_gap == pytest.approx(0.3)
    assert result.total_potential_uncertainty == pytest.approx(uncertainty)
    assert result.conditional_exact_gap_lower_bound == pytest.approx(
        0.3 - 2.0 * uncertainty
    )
    assert result.conditional_tail_exponent_upper_bound == pytest.approx(
        uncertainty - lambda_effective
    )
    assert result.admissible_low_mode_error_for_gap == pytest.approx(
        max(0.0, 0.15 - uncertainty)
    )
    assert result.admissible_low_mode_error_for_normalizability == pytest.approx(
        max(0.0, lambda_effective - uncertainty)
    )
    assert result.conditional_gap_positive
    assert result.conditional_supplied_multiplier_normalizable
    assert result.conditional_only
    assert not result.continuum_source_enclosed
    assert result.closed
    assert result.status == "chapter6_projected_generator_isolation_conditional"


def test_warning_safe_matrix_vector_product_matches_explicit_sum() -> None:
    matrix = np.asarray(
        [
            [1.0, -2.0, 3.0],
            [0.5, 4.0, -1.0],
        ]
    )
    vector = np.asarray([2.0, -0.25, 0.75])
    expected = np.asarray(
        [
            sum(row[index] * vector[index] for index in range(len(vector)))
            for row in matrix
        ]
    )

    with np.errstate(all="raise"):
        actual = chapter6_wlc_source_tail._warning_safe_matrix_vector(
            matrix,
            vector,
        )

    assert actual == pytest.approx(expected)
    assert np.all(np.isfinite(actual))


def test_projected_generator_uncertainty_consumes_conditional_margins() -> None:
    arguments = dict(
        maximum_degree=20,
        field_coefficients=np.zeros(10),
        molecular_density=1.0,
        angular_excluded_scale=0.5,
        persistence_length=10.0,
        lambda_effective=0.5,
        summation_terminal_degree=400,
    )
    baseline = evaluate_chapter6_projected_generator_isolation(
        **arguments,
        low_mode_error_bound=0.0,
    )
    shifted = evaluate_chapter6_projected_generator_isolation(
        **arguments,
        low_mode_error_bound=0.01,
    )

    assert shifted.total_potential_uncertainty == pytest.approx(
        baseline.total_potential_uncertainty + 0.01
    )
    assert shifted.conditional_exact_gap_lower_bound == pytest.approx(
        baseline.conditional_exact_gap_lower_bound - 0.02
    )
    assert shifted.conditional_tail_exponent_upper_bound == pytest.approx(
        baseline.conditional_tail_exponent_upper_bound + 0.01
    )
    assert shifted.admissible_low_mode_error_for_gap == pytest.approx(
        baseline.admissible_low_mode_error_for_gap
    )


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"field_coefficients": np.zeros(9)}, ValueError),
        ({"field_coefficients": np.full(10, np.nan)}, ValueError),
        ({"persistence_length": True}, TypeError),
        ({"persistence_length": 0.0}, ValueError),
        ({"lambda_effective": False}, TypeError),
        ({"lambda_effective": math.inf}, ValueError),
        ({"low_mode_error_bound": True}, TypeError),
        ({"low_mode_error_bound": -1e-3}, ValueError),
    ],
)
def test_projected_generator_rejects_invalid_inputs(
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "maximum_degree": 20,
        "field_coefficients": np.zeros(10),
        "molecular_density": 1.0,
        "angular_excluded_scale": 0.5,
        "persistence_length": 10.0,
        "lambda_effective": 0.5,
        "low_mode_error_bound": 0.0,
        "summation_terminal_degree": 400,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_projected_generator_isolation(**arguments)


def test_axisymmetric_second_moment_marginal_matches_direct_length_sum(
    degree_twelve_axisymmetric_root,
) -> None:
    root = degree_twelve_axisymmetric_root
    result = evaluate_chapter6_axisymmetric_second_moment_marginal(root)
    population = root.result.state.spectral_population
    propagator = root.result.state.propagator
    exponents = propagator.eigenvalues - root.result.lambda_effective
    eigenvectors = propagator.eigenvectors
    projections = eigenvectors[0, :]
    transformed = np.einsum(
        "ia,cij,jb->cab",
        eigenvectors,
        propagator.basis.gaunt_tensors,
        eigenvectors,
        optimize=True,
    )
    direct = np.zeros(len(propagator.basis.degrees))
    gaps = exponents[:, None] - exponents[None, :]
    for length in range(1, 201):
        exponential = np.exp(length * exponents)
        divided = np.empty_like(gaps)
        nonzero = gaps != 0.0
        np.divide(
            exponential[:, None] - exponential[None, :],
            gaps,
            out=divided,
            where=nonzero,
        )
        diagonal = np.diag_indices_from(divided)
        divided[diagonal] = length * exponential
        direct += length * math.exp(-0.3) * np.einsum(
            "i,j,ij,cij->c",
            projections,
            projections,
            divided,
            transformed,
            optimize=True,
        )

    assert np.allclose(
        result.weighted_harmonic_densities,
        direct,
        rtol=2e-11,
        atol=2e-12,
    )
    assert result.weighted_harmonic_densities[0] == pytest.approx(
        population.second_length_moment,
        rel=5e-12,
    )
    assert result.second_moment_reconstruction_error < 5e-10
    assert result.normalized_harmonic_coefficients[0] == pytest.approx(1.0)
    assert result.algebraically_closed


def test_axisymmetric_second_moment_marginal_separates_global_polynomial_cap(
    degree_twelve_axisymmetric_root,
) -> None:
    result = evaluate_chapter6_axisymmetric_second_moment_marginal(
        degree_twelve_axisymmetric_root,
        diagnostic_grid_points=20001,
    )
    degrees = degree_twelve_axisymmetric_root.result.state.basis.degrees
    coefficients = result.normalized_harmonic_coefficients
    expected_cap = float(
        np.sum(np.abs(coefficients) * np.sqrt(2.0 * degrees + 1.0))
    )
    expected_endpoint = float(
        np.sum(coefficients * np.sqrt(2.0 * degrees + 1.0))
    )

    assert result.polynomial_global_cap == pytest.approx(expected_cap)
    assert result.parallel_endpoint_value == pytest.approx(expected_endpoint)
    assert result.sampled_maximum <= result.polynomial_global_cap + 1e-12
    assert result.sampled_minimum < 0.0
    assert result.coefficients_nonnegative
    assert not result.diagnostic_nodes.flags.writeable
    assert not result.diagnostic_values.flags.writeable
    assert result.status == "chapter6_axisymmetric_second_moment_marginal_closed"


@pytest.mark.parametrize("grid_points", [True, 2, 10.5])
def test_axisymmetric_second_moment_marginal_rejects_invalid_grid(
    degree_twelve_axisymmetric_root,
    grid_points,
) -> None:
    error = TypeError if isinstance(grid_points, (bool, float)) else ValueError
    with pytest.raises(error):
        evaluate_chapter6_axisymmetric_second_moment_marginal(
            degree_twelve_axisymmetric_root,
            diagnostic_grid_points=grid_points,
        )


def test_wlc_source_lift_diagnostic_closes_finite_budget(
    degree_twelve_axisymmetric_root,
) -> None:
    root = degree_twelve_axisymmetric_root
    result = evaluate_chapter6_wlc_source_lift_diagnostic(
        root,
        lift_degrees=(16, 20, 28),
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
        jacobian_step=1e-6,
    )
    singular_values = np.linalg.svd(result.finite_jacobian, compute_uv=False)
    expected_condition = float(singular_values[0] / singular_values[-1])

    assert np.array_equal(result.lift_degrees, np.array([16, 20, 28]))
    assert np.allclose(result.jacobian_singular_values, singular_values)
    assert result.jacobian_inverse_norm == pytest.approx(
        1.0 / singular_values[-1]
    )
    assert result.jacobian_condition_number == pytest.approx(expected_condition)
    for index, residual in enumerate(result.lift_residual_vectors):
        assert result.total_residual_norms[index] == pytest.approx(
            np.linalg.norm(residual)
        )
        assert result.total_residual_norms[index] ** 2 == pytest.approx(
            result.low_field_residual_norms[index] ** 2
            + result.high_field_residual_norms[index] ** 2
            + result.mass_residuals[index] ** 2
        )
    assert result.newton_correction_indicator == pytest.approx(
        result.jacobian_inverse_norm * result.total_residual_norms[-1]
    )
    assert result.rigorous_tail_correction_indicator == pytest.approx(
        result.jacobian_inverse_norm * result.source_tail.field_l2_tail_bound
    )
    assert result.observed_high_sector_contraction < 1.0
    assert result.universal_harnack_high_sector_contraction > 1.0
    assert result.observed_high_sector_contractive
    assert not result.universal_harnack_high_sector_contractive
    assert not result.low_projection_certified
    assert not result.source_specific_p2_certified
    assert not result.newton_lipschitz_certified
    assert not result.continuum_source_enclosed
    assert result.finite_diagnostic_closed
    assert result.status == "chapter6_wlc_source_lift_diagnostic_closed"


@pytest.mark.parametrize(
    "lift_degrees",
    [(), (12,), (15,), (20, 16), (16, 16)],
)
def test_wlc_source_lift_rejects_invalid_degree_schedule(
    degree_twelve_axisymmetric_root,
    lift_degrees,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter6_wlc_source_lift_diagnostic(
            degree_twelve_axisymmetric_root,
            lift_degrees=lift_degrees,
            beta_stacking_energy=0.3,
            angular_excluded_scale=0.7,
            maier_saupe_strength=0.4,
        )


def test_wlc_source_lift_rejects_invalid_root_and_step(
    degree_twelve_axisymmetric_root,
) -> None:
    with pytest.raises(TypeError, match="root"):
        evaluate_chapter6_wlc_source_lift_diagnostic(
            object(),
            lift_degrees=(16,),
            beta_stacking_energy=0.3,
            angular_excluded_scale=0.7,
            maier_saupe_strength=0.4,
        )
    with pytest.raises(ValueError, match="converged"):
        evaluate_chapter6_wlc_source_lift_diagnostic(
            replace(degree_twelve_axisymmetric_root, converged=False),
            lift_degrees=(16,),
            beta_stacking_energy=0.3,
            angular_excluded_scale=0.7,
            maier_saupe_strength=0.4,
        )
    with pytest.raises(ValueError, match="jacobian_step"):
        evaluate_chapter6_wlc_source_lift_diagnostic(
            degree_twelve_axisymmetric_root,
            lift_degrees=(16,),
            beta_stacking_energy=0.3,
            angular_excluded_scale=0.7,
            maier_saupe_strength=0.4,
            jacobian_step=0.0,
        )


def _closed_source_checker_row(
    maximum_degree: int = 12,
) -> source_checker.Chapter6WLCSourceTailRow:
    molecular_density = 0.1
    excluded_scale = 0.7
    meanfield = 0.4
    persistence_length = 10.0
    multiplier = 1.0
    second_moment = 100.0
    field = np.zeros(maximum_degree // 2)
    field[0] = -0.05
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=maximum_degree,
        field_coefficients=field,
        molecular_density=molecular_density,
        angular_excluded_scale=excluded_scale,
        persistence_length=persistence_length,
        lambda_effective=multiplier,
    )
    source = isolation.source_tail
    finite_cap = 1.2
    next_eigenvalue = -chapter6_onsager_even_eigenvalue_closed_form(
        maximum_degree + 2
    )
    observed_contraction = (
        2.0
        * excluded_scale
        * second_moment
        * finite_cap
        * next_eigenvalue
    )
    field_bound = source_checker.chapter6_self_consistent_field_oscillation_bound(
        molecular_density,
        excluded_scale,
        meanfield,
    )
    harnack = source_checker.evaluate_chapter6_wlc_harnack_schedule(
        field_oscillation_bound=field_bound,
        persistence_length=persistence_length,
        contour_times=source_checker.CHAPTER6_SOURCE_TAIL_CONTOUR_TIMES,
        terminal_degree=source_checker.CHAPTER6_SOURCE_TAIL_TERMINAL_DEGREE,
        grid_points=source_checker.CHAPTER6_SOURCE_TAIL_GRID_POINTS,
    )
    universal_contraction = (
        2.0
        * excluded_scale
        * second_moment
        * harnack.best.marginal_density_cap
        * next_eigenvalue
    )
    lift_low = 0.01
    lift_high = 0.02
    lift_mass = 0.003
    lift_total = math.sqrt(
        lift_low**2 + lift_high**2 + lift_mass**2
    )
    inverse_norm = 2.5
    return source_checker.Chapter6WLCSourceTailRow(
        maximum_degree=maximum_degree,
        molecular_density=molecular_density,
        angular_excluded_scale=excluded_scale,
        maier_saupe_strength=meanfield,
        persistence_length=persistence_length,
        lambda_effective=multiplier,
        second_length_moment=second_moment,
        field_coefficients=field,
        root_max_abs_residual=1e-12,
        order_parameter=0.2,
        dominant_tail_exponent=-0.1,
        source_linf_tail_bound=source.field_linf_tail_bound,
        source_l2_tail_bound=source.field_l2_tail_bound,
        projected_isolation_gap=isolation.projected_isolation_gap,
        ritz_residual_norm=isolation.ritz_residual_norm,
        temple_eigenvalue_correction=(
            isolation.temple_eigenvalue_correction
        ),
        conditional_exact_gap_lower_bound=(
            isolation.conditional_exact_gap_lower_bound
        ),
        conditional_tail_exponent_upper_bound=(
            isolation.conditional_tail_exponent_upper_bound
        ),
        admissible_low_mode_error_for_gap=(
            isolation.admissible_low_mode_error_for_gap
        ),
        admissible_low_mode_error_for_normalizability=(
            isolation.admissible_low_mode_error_for_normalizability
        ),
        jacobian_inverse_norm=inverse_norm,
        jacobian_condition_number=12.0,
        lift_degrees=(
            maximum_degree + 4,
            maximum_degree + 8,
            maximum_degree + 16,
        ),
        lift_low_residual_norm=lift_low,
        lift_high_residual_norm=lift_high,
        lift_mass_residual=lift_mass,
        lift_total_residual_norm=lift_total,
        newton_correction_indicator=inverse_norm * lift_total,
        rigorous_tail_correction_indicator=(
            inverse_norm * source.field_l2_tail_bound
        ),
        finite_polynomial_cap=finite_cap,
        finite_marginal_minimum=-0.01,
        observed_high_sector_contraction=observed_contraction,
        universal_harnack_high_sector_contraction=universal_contraction,
        root_converged=True,
        ordered_branch=True,
        tails_normalizable=True,
        source_tail_closed=True,
        projected_generator_closed=True,
        lift_diagnostic_closed=True,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        newton_lipschitz_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def test_source_tail_checker_accepts_closed_formula_row() -> None:
    row = _closed_source_checker_row()
    assert source_checker._failed_gate(
        row,
        expected_maximum_degree=12,
    ) is None


@pytest.mark.parametrize(
    ("replacement", "gate"),
    [
        ({"source_linf_tail_bound": 9.0}, "source_tail_identity"),
        ({"temple_eigenvalue_correction": 9.0}, "temple_identity"),
        ({"conditional_exact_gap_lower_bound": 9.0}, "conditional_gap"),
        ({"admissible_low_mode_error_for_gap": 9.0}, "admissible_radii"),
        ({"jacobian_inverse_norm": 0.0}, "jacobian_inverse"),
        ({"lift_total_residual_norm": 9.0}, "lift_residual_decomposition"),
        ({"finite_polynomial_cap": 0.0}, "finite_marginal_cap"),
        ({"observed_high_sector_contraction": 9.0}, "high_contraction"),
        ({"ordered_branch": False}, "ordered_branch"),
        ({"lift_degrees": (16, 20, 24)}, "refinement_degree"),
        ({"low_projection_certified": True}, "claim_boundary"),
        ({"source_specific_p2_certified": True}, "claim_boundary"),
        ({"newton_lipschitz_certified": True}, "claim_boundary"),
        ({"continuum_source_enclosed": True}, "claim_boundary"),
        ({"continuum_coercivity": True}, "claim_boundary"),
    ],
)
def test_source_tail_checker_fails_closed_on_corrupted_rows(
    replacement: dict[str, object],
    gate: str,
) -> None:
    row = replace(_closed_source_checker_row(), **replacement)
    assert source_checker._failed_gate(
        row,
        expected_maximum_degree=12,
    ) == gate


def test_source_tail_checker_smoke_accepts_injected_row(capsys) -> None:
    def evaluator(maximum_degree, initial_field):
        assert maximum_degree == 12
        assert initial_field is None
        row = _closed_source_checker_row(maximum_degree)
        return row, row.field_coefficients

    assert source_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    ) == 0
    output = capsys.readouterr().out
    assert "low_projection_certified=0" in output
    assert "source_specific_p2_certified=0" in output
    assert "newton_lipschitz_certified=0" in output
    assert "continuum_source_enclosed=0" in output
    assert "continuum_coercivity=0" in output
    assert "check=passed" in output

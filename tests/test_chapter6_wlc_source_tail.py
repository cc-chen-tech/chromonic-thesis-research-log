from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
    evaluate_chapter6_projected_generator_isolation,
)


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

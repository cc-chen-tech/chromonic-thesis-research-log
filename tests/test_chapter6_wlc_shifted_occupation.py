from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_source_tail as source_checker
from chromonic.chapter6_wlc_shifted_occupation import (
    evaluate_chapter6_projected_shifted_occupation,
    evaluate_chapter6_shifted_occupation_radius,
)


@pytest.fixture(scope="module")
def degree_twenty_root():
    root = source_checker._solve_refined_root(12, None)
    for degree in (16, 20):
        seed = np.zeros(degree // 2)
        field = root.result.state.field_coefficients
        seed[: len(field)] = field
        root = source_checker._solve_refined_root(degree, seed)
    return root


def _direct_shifted_modes(root, field_error_bound: float, terminal: int) -> np.ndarray:
    state = root.result.state
    propagator = state.propagator
    exponents = (
        propagator.eigenvalues
        - (root.result.lambda_effective - field_error_bound)
    )
    eigenvectors = propagator.eigenvectors
    projections = eigenvectors[0, :]
    transformed = np.einsum(
        "ia,cij,jb->cab",
        eigenvectors,
        propagator.basis.gaunt_tensors,
        eigenvectors,
        optimize=True,
    )
    gaps = exponents[:, None] - exponents[None, :]
    result = np.zeros(len(propagator.basis.degrees))
    for length in range(1, terminal + 1):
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
        result += length * math.exp(-0.3) * np.einsum(
            "i,j,ij,cij->c",
            projections,
            projections,
            divided,
            transformed,
            optimize=True,
        )
    return result


@pytest.mark.parametrize("field_error_bound", [0.0, 0.05])
def test_projected_shifted_occupation_matches_direct_length_sum(
    degree_twenty_root,
    field_error_bound: float,
) -> None:
    result = evaluate_chapter6_projected_shifted_occupation(
        degree_twenty_root,
        field_error_bound=field_error_bound,
        transfer_maximum_degree=20,
        diagnostic_grid_points=20001,
    )
    direct = _direct_shifted_modes(
        degree_twenty_root,
        field_error_bound,
        terminal=300,
    )

    assert np.allclose(
        result.raw_occupation_modes,
        direct,
        rtol=2e-11,
        atol=2e-11,
    )
    assert result.raw_second_length_moment == pytest.approx(
        result.raw_occupation_modes[0]
    )
    assert result.shifted_lambda_effective == pytest.approx(
        degree_twenty_root.result.lambda_effective - field_error_bound
    )
    assert result.shifted_spectral_margin == pytest.approx(
        result.shifted_lambda_effective
        - result.transfer_propagator.dominant_eigenvalue
    )
    assert result.shifted_spectral_margin > 0.0
    assert result.comparison_theorem_closed
    assert result.finite_projected_algebra_closed


def test_projected_shifted_occupation_reconstructs_raw_cap_without_clipping(
    degree_twenty_root,
) -> None:
    result = evaluate_chapter6_projected_shifted_occupation(
        degree_twenty_root,
        field_error_bound=0.05,
        transfer_maximum_degree=20,
        diagnostic_grid_points=20001,
    )
    expected = np.zeros_like(result.diagnostic_nodes)
    for coefficient, degree in zip(
        result.raw_occupation_modes,
        result.transfer_propagator.basis.degrees,
    ):
        legendre = np.zeros(int(degree) + 1)
        legendre[int(degree)] = 1.0
        expected += (
            coefficient
            * math.sqrt(2.0 * degree + 1.0)
            * np.polynomial.legendre.legval(
                result.diagnostic_nodes,
                legendre,
            )
        )

    assert np.allclose(result.diagnostic_values, expected)
    assert result.sampled_minimum == pytest.approx(float(np.min(expected)))
    assert result.sampled_maximum == pytest.approx(float(np.max(expected)))
    assert result.finite_projected_p2_cap == pytest.approx(
        result.sampled_maximum
        / degree_twenty_root.result.state.target_molecular_density
    )
    assert result.sampled_minimum > 0.0
    assert not result.raw_occupation_modes.flags.writeable
    assert not result.diagnostic_nodes.flags.writeable
    assert not result.diagnostic_values.flags.writeable
    assert not result.reference_transfer_enclosed
    assert not result.source_specific_p2_certified
    assert result.status == "chapter6_projected_shifted_occupation_finite"


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"field_error_bound": True}, TypeError),
        ({"field_error_bound": -0.1}, ValueError),
        ({"transfer_maximum_degree": True}, TypeError),
        ({"transfer_maximum_degree": 19}, ValueError),
        ({"transfer_maximum_degree": 16}, ValueError),
        ({"diagnostic_grid_points": 2}, ValueError),
        ({"diagnostic_grid_points": 10.5}, TypeError),
    ],
)
def test_projected_shifted_occupation_rejects_invalid_inputs(
    degree_twenty_root,
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "root": degree_twenty_root,
        "field_error_bound": 0.0,
        "transfer_maximum_degree": 20,
        "diagnostic_grid_points": 20001,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_projected_shifted_occupation(**arguments)


def test_projected_shifted_occupation_rejects_bad_root_and_pole(
    degree_twenty_root,
) -> None:
    with pytest.raises(TypeError, match="root"):
        evaluate_chapter6_projected_shifted_occupation(
            object(),
            field_error_bound=0.0,
            transfer_maximum_degree=20,
        )
    with pytest.raises(ValueError, match="converged"):
        evaluate_chapter6_projected_shifted_occupation(
            replace(degree_twenty_root, converged=False),
            field_error_bound=0.0,
            transfer_maximum_degree=20,
        )
    margin = -degree_twenty_root.result.state.spectral_population.tail_exponent
    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter6_projected_shifted_occupation(
            degree_twenty_root,
            field_error_bound=margin,
            transfer_maximum_degree=20,
        )


def test_shifted_occupation_cap_is_monotone_in_field_error(
    degree_twenty_root,
) -> None:
    results = [
        evaluate_chapter6_projected_shifted_occupation(
            degree_twenty_root,
            field_error_bound=error,
            transfer_maximum_degree=20,
        )
        for error in (0.0, 0.05, 0.10)
    ]

    assert results[0].shifted_spectral_margin > results[1].shifted_spectral_margin
    assert results[1].shifted_spectral_margin > results[2].shifted_spectral_margin
    assert results[0].finite_projected_p2_cap < results[1].finite_projected_p2_cap
    assert results[1].finite_projected_p2_cap < results[2].finite_projected_p2_cap
    assert results[0].raw_second_length_moment < results[1].raw_second_length_moment
    assert results[1].raw_second_length_moment < results[2].raw_second_length_moment


def test_shifted_occupation_radius_brackets_contraction_crossing(
    degree_twenty_root,
) -> None:
    result = evaluate_chapter6_shifted_occupation_radius(
        degree_twenty_root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=0.7,
        transfer_maximum_degree=20,
        maximum_low_mode_error=0.20,
        radius_tolerance=1e-7,
    )
    lower = evaluate_chapter6_projected_shifted_occupation(
        degree_twenty_root,
        field_error_bound=result.lower_total_field_error,
        transfer_maximum_degree=20,
    )
    upper = evaluate_chapter6_projected_shifted_occupation(
        degree_twenty_root,
        field_error_bound=result.upper_total_field_error,
        transfer_maximum_degree=20,
    )

    assert result.base_contractive
    assert result.positive_radius
    assert not result.radius_limited_by_search_ceiling
    assert result.lower_contraction < 1.0
    assert result.upper_contraction >= 1.0
    assert result.upper_low_mode_error - result.lower_low_mode_error <= 1e-7
    assert result.lower_contraction == pytest.approx(
        lower.finite_projected_p2_cap / result.contraction_p2_threshold
    )
    assert result.upper_contraction == pytest.approx(
        upper.finite_projected_p2_cap / result.contraction_p2_threshold
    )
    assert result.occupation_radius_lower_bound == pytest.approx(
        result.lower_low_mode_error
    )
    assert 0.05 < result.occupation_radius_lower_bound < 0.10
    assert result.finite_radius_closed
    assert not result.low_projection_certified
    assert not result.reference_transfer_enclosed
    assert not result.source_specific_p2_certified
    assert result.status == "chapter6_shifted_occupation_radius_finite"


def test_shifted_occupation_radius_is_zero_when_base_is_noncontractive(
    degree_twenty_root,
) -> None:
    result = evaluate_chapter6_shifted_occupation_radius(
        degree_twenty_root,
        source_tail_linf_bound=0.18,
        angular_excluded_scale=0.7,
        transfer_maximum_degree=20,
        maximum_low_mode_error=0.05,
        radius_tolerance=1e-7,
    )

    assert result.base_contraction > 1.0
    assert not result.base_contractive
    assert result.occupation_radius_lower_bound == 0.0
    assert result.lower_low_mode_error == 0.0
    assert result.upper_low_mode_error == 0.0
    assert not result.positive_radius
    assert result.finite_radius_closed


def test_shifted_occupation_radius_reports_search_ceiling(
    degree_twenty_root,
) -> None:
    result = evaluate_chapter6_shifted_occupation_radius(
        degree_twenty_root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=0.7,
        transfer_maximum_degree=20,
        maximum_low_mode_error=0.01,
        radius_tolerance=1e-7,
    )

    assert result.base_contractive
    assert result.radius_limited_by_search_ceiling
    assert result.occupation_radius_lower_bound == pytest.approx(0.01)
    assert result.lower_low_mode_error == pytest.approx(0.01)
    assert result.upper_low_mode_error == pytest.approx(0.01)
    assert result.lower_contraction < 1.0
    assert result.upper_contraction == pytest.approx(result.lower_contraction)


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"source_tail_linf_bound": True}, TypeError),
        ({"source_tail_linf_bound": -0.1}, ValueError),
        ({"angular_excluded_scale": 0.0}, ValueError),
        ({"maximum_low_mode_error": -0.1}, ValueError),
        ({"radius_tolerance": 0.0}, ValueError),
        ({"radius_tolerance": False}, TypeError),
    ],
)
def test_shifted_occupation_radius_rejects_invalid_inputs(
    degree_twenty_root,
    replacement: dict[str, object],
    error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "root": degree_twenty_root,
        "source_tail_linf_bound": 0.0,
        "angular_excluded_scale": 0.7,
        "transfer_maximum_degree": 20,
        "maximum_low_mode_error": 0.2,
        "radius_tolerance": 1e-7,
    }
    arguments.update(replacement)
    with pytest.raises(error):
        evaluate_chapter6_shifted_occupation_radius(**arguments)

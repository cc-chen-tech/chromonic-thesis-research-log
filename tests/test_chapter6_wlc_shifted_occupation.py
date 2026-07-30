from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_source_tail as source_checker
from scripts import check_chapter6_wlc_shifted_occupation as shifted_checker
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


def test_shifted_occupation_radius_keeps_tolerance_below_spectral_pole(
    degree_twenty_root,
) -> None:
    result = evaluate_chapter6_shifted_occupation_radius(
        degree_twenty_root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=0.7,
        transfer_maximum_degree=20,
        maximum_low_mode_error=1.0,
        radius_tolerance=1e-7,
    )

    assert result.positive_radius
    assert result.upper_total_field_error < (
        result.base_occupation.shifted_spectral_margin
    )
    assert result.upper_low_mode_error - result.lower_low_mode_error <= 1e-7
    assert result.lower_contraction < 1.0 <= result.upper_contraction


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


def _closed_checker_row(
    maximum_degree: int,
    *,
    base_contractive: bool,
) -> shifted_checker.Chapter6WLCShiftedOccupationRow:
    molecular_density = 2.7
    second_moment = 21.0
    excluded_scale = 0.7
    source = shifted_checker.chapter6_axisymmetric_source_tail_bound(
        maximum_degree,
        molecular_density,
        excluded_scale,
    )
    next_eigenvalue = -shifted_checker.chapter6_onsager_even_eigenvalue_closed_form(
        maximum_degree + 2
    )
    threshold = 1.0 / (
        2.0 * excluded_scale * second_moment * next_eigenvalue
    )
    base_ratio = 0.1 if base_contractive else 2.0
    finest_cap = base_ratio * threshold
    transfer_degrees = (
        maximum_degree,
        maximum_degree + 20,
        maximum_degree + 40,
        maximum_degree + 60,
    )
    caps = tuple(finest_cap * (1.0 - 1e-5 * index) for index in (3, 2, 1, 0))
    spread = max(abs(value - caps[-1]) for value in caps) / caps[-1]
    if base_contractive:
        radius_lower = 0.12
        radius_upper = 0.12000005
        lower_cap = 0.999 * threshold
        upper_cap = 1.001 * threshold
        lower_contraction = 0.999
        upper_contraction = 1.001
        combined = min(radius_lower, 0.20, 0.18)
    else:
        radius_lower = 0.0
        radius_upper = 0.0
        lower_cap = finest_cap
        upper_cap = finest_cap
        lower_contraction = base_ratio
        upper_contraction = base_ratio
        combined = 0.0
    zero_margin = 0.25
    return shifted_checker.Chapter6WLCShiftedOccupationRow(
        maximum_degree=maximum_degree,
        molecular_density=molecular_density,
        second_length_moment=second_moment,
        lambda_effective=1.9,
        root_max_abs_residual=1e-12,
        order_parameter=0.7,
        dominant_tail_exponent=-0.25,
        source_linf_tail_bound=source.field_linf_tail_bound,
        zero_error_spectral_margin=zero_margin,
        base_shifted_spectral_margin=zero_margin - source.field_linf_tail_bound,
        transfer_degrees=transfer_degrees,
        transfer_caps=caps,
        transfer_relative_spread=spread,
        finest_transfer_cap=finest_cap,
        contraction_p2_threshold=threshold,
        base_contraction=base_ratio,
        occupation_radius_lower_bound=radius_lower,
        occupation_radius_upper_bound=radius_upper,
        radius_lower_cap=lower_cap,
        radius_upper_cap=upper_cap,
        radius_lower_contraction=lower_contraction,
        radius_upper_contraction=upper_contraction,
        generator_gap_radius=0.20,
        generator_tail_radius=0.18,
        combined_conditional_radius=combined,
        root_converged=True,
        ordered_branch=True,
        finite_tails_normalizable=True,
        source_tail_closed=True,
        projected_generator_closed=True,
        finite_transfer_schedule_closed=True,
        finite_radius_closed=True,
        low_projection_certified=False,
        reference_transfer_enclosed=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


@pytest.mark.parametrize(
    ("maximum_degree", "expected"),
    [(20, False), (40, True), (60, True)],
)
def test_shifted_occupation_checker_accepts_formula_rows(
    maximum_degree: int,
    expected: bool,
) -> None:
    row = _closed_checker_row(
        maximum_degree,
        base_contractive=expected,
    )
    assert shifted_checker._failed_gate(
        row,
        expected_maximum_degree=maximum_degree,
        expected_base_contractive=expected,
    ) is None


@pytest.mark.parametrize(
    ("replacement", "gate"),
    [
        ({"source_linf_tail_bound": 9.0}, "source_tail_identity"),
        ({"base_shifted_spectral_margin": 9.0}, "shifted_margin_identity"),
        ({"finest_transfer_cap": 9.0}, "finite_cap_identity"),
        ({"contraction_p2_threshold": 9.0}, "contraction_threshold"),
        ({"transfer_degrees": (60, 80, 100, 118)}, "transfer_schedule"),
        ({"occupation_radius_upper_bound": 0.2}, "radius_bracket"),
        ({"combined_conditional_radius": 0.5}, "combined_radius"),
        ({"root_converged": False}, "root"),
        ({"low_projection_certified": True}, "claim_boundary"),
        ({"reference_transfer_enclosed": True}, "claim_boundary"),
        ({"source_specific_p2_certified": True}, "claim_boundary"),
        ({"continuum_source_enclosed": True}, "claim_boundary"),
        ({"continuum_coercivity": True}, "claim_boundary"),
    ],
)
def test_shifted_occupation_checker_fails_closed_on_corruption(
    replacement: dict[str, object],
    gate: str,
) -> None:
    row = replace(
        _closed_checker_row(60, base_contractive=True),
        **replacement,
    )
    assert shifted_checker._failed_gate(
        row,
        expected_maximum_degree=60,
        expected_base_contractive=True,
    ) == gate


def test_shifted_occupation_checker_rejects_wrong_crossing() -> None:
    row = _closed_checker_row(60, base_contractive=True)
    assert shifted_checker._failed_gate(
        row,
        expected_maximum_degree=60,
        expected_base_contractive=False,
    ) == "refinement_crossing"


def test_shifted_occupation_checker_smoke_accepts_injected_row(capsys) -> None:
    def evaluator(maximum_degree):
        assert maximum_degree == 60
        return _closed_checker_row(60, base_contractive=True)

    assert shifted_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    ) == 0
    output = capsys.readouterr().out
    assert "reference_transfer_enclosed=0" in output
    assert "source_specific_p2_certified=0" in output
    assert "continuum_coercivity=0" in output
    assert "check=passed" in output

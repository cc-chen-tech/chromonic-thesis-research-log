from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_finite_band_source_response import (
    Chapter6WLCFiniteBandModalResponse,
    evaluate_chapter6_fixed_mass_response_psd_theorem,
    evaluate_chapter6_wlc_finite_band_source_response,
)


EXPECTED_DEGREES = tuple(range(10, 242, 2))


def test_fixed_mass_psd_theorem_is_scalar_covariance_schur_complement():
    theorem = evaluate_chapter6_fixed_mass_response_psd_theorem(
        normalized_fixed_mass_hessian_identified=True,
        energy_whitening_isometry_certified=True,
        mass_susceptibility_positive=True,
    )

    assert theorem.closed
    assert theorem.log_partition_covariance_psd
    assert theorem.scalar_density_constraint
    assert theorem.fixed_mass_schur_complement_psd

    failed = evaluate_chapter6_fixed_mass_response_psd_theorem(
        normalized_fixed_mass_hessian_identified=True,
        energy_whitening_isometry_certified=True,
        mass_susceptibility_positive=False,
    )
    assert not failed.closed
    unidentified = evaluate_chapter6_fixed_mass_response_psd_theorem(
        normalized_fixed_mass_hessian_identified=False,
        energy_whitening_isometry_certified=True,
        mass_susceptibility_positive=True,
    )
    assert not unidentified.closed


def _modal_rows(
    *,
    diagonal_total: float = 0.0082,
    cross_total: float = 0.018,
) -> tuple[Chapter6WLCFiniteBandModalResponse, ...]:
    diagonal = diagonal_total / len(EXPECTED_DEGREES)
    component = cross_total / math.sqrt(4 * len(EXPECTED_DEGREES))
    return tuple(
        Chapter6WLCFiniteBandModalResponse(
            degree=degree,
            diagonal_response_upper=diagonal,
            low_cross_component_uppers=(component,) * 4,
            modal_response_enclosed=True,
            status="chapter6_finite_band_modal_response_enclosed",
        )
        for degree in EXPECTED_DEGREES
    )


def _evaluate(rows=None, **overrides):
    arguments = {
        "modal_responses": _modal_rows() if rows is None else rows,
        "low_response_upper": 0.712663379440343,
        "tail_response_upper": 0.00437167343111419,
        "low_residual_upper": 0.0,
        "high_residual_upper": 0.00396112993373436,
        "low_coordinate_radius": 0.0045 / 16,
        "high_working_radius": 0.0045,
        "exterior_cross_upper": 0.00708784626637902,
        "finite_band_cross_taylor_upper": 0.018,
        "finite_band_cross_taylor_certified": True,
        "fixed_mass_response_psd_certified": True,
        "small_box_response_certified": True,
        "exterior_cross_certified": True,
        "tail_response_certified": True,
        "same_operator_response_certified": True,
        "low_residual_energy_norm_certified": True,
        "authoritative_source_evaluated": True,
    }
    arguments.update(overrides)
    return evaluate_chapter6_wlc_finite_band_source_response(**arguments)


def test_exact_modal_cover_closes_finite_l200_linear_schur_budget():
    result = _evaluate()

    assert result.closed
    assert result.finite_band_degrees == EXPECTED_DEGREES
    assert result.modal_record_count == 116
    assert result.finite_band_diagonal_response_upper >= 0.0082
    assert result.finite_band_cross_response_upper >= 0.018
    assert result.direct_modal_cross_diagnostic_upper >= 0.018
    assert result.low_correction_upper <= result.low_coordinate_radius
    assert result.high_correction_upper <= result.high_working_radius
    assert result.finite_band_diagonal_certified
    assert result.finite_band_cross_certified
    assert result.finite_l200_response_certified
    assert result.finite_l200_linear_schur_certified
    assert not result.finite_l200_nonlinear_source_certified
    assert not result.nonzero_p10_base
    assert not result.nonzero_p12_plus_base
    assert not result.continuum_source
    assert not result.continuum_coercivity
    assert not result.full_sphere


@pytest.mark.parametrize("mutation", ("missing", "duplicate", "foreign"))
def test_modal_cover_rejects_nonexact_degree_keys(mutation):
    rows = list(_modal_rows())
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[-1] = Chapter6WLCFiniteBandModalResponse(
            degree=242,
            diagonal_response_upper=1e-6,
            low_cross_component_uppers=(1e-6,) * 4,
            modal_response_enclosed=True,
            status="chapter6_finite_band_modal_response_enclosed",
        )

    with pytest.raises(ValueError, match="degree"):
        _evaluate(tuple(rows))


def test_modal_cover_rejects_failed_record():
    rows = list(_modal_rows())
    row = rows[4]
    rows[4] = Chapter6WLCFiniteBandModalResponse(
        degree=row.degree,
        diagonal_response_upper=row.diagonal_response_upper,
        low_cross_component_uppers=row.low_cross_component_uppers,
        modal_response_enclosed=False,
        status="chapter6_finite_band_modal_response_open",
    )

    with pytest.raises(ValueError, match="enclosed"):
        _evaluate(tuple(rows))


def test_three_block_budget_fails_closed_when_response_is_too_large():
    result = _evaluate(
        _modal_rows(diagonal_total=0.2, cross_total=0.08),
        finite_band_cross_taylor_upper=0.08,
    )

    assert result.finite_band_diagonal_certified
    assert result.finite_band_cross_certified
    assert not result.finite_l200_linear_schur_certified
    assert not result.closed
    assert not result.continuum_source


def test_direct_modal_cross_is_diagnostic_not_the_schur_input():
    result = _evaluate(
        _modal_rows(cross_total=0.08),
        finite_band_cross_taylor_upper=0.018,
    )

    assert result.direct_modal_cross_diagnostic_upper >= 0.08
    assert result.finite_band_cross_response_upper >= 0.018
    assert result.finite_band_cross_response_upper < 0.019
    assert result.closed


def test_taylor_cross_prerequisite_fails_closed():
    result = _evaluate(finite_band_cross_taylor_certified=False)

    assert not result.finite_band_cross_certified
    assert not result.finite_l200_response_certified
    assert not result.finite_l200_linear_schur_certified
    assert not result.closed


def test_trace_bound_requires_fixed_mass_psd_theorem():
    result = _evaluate(fixed_mass_response_psd_certified=False)

    assert not result.positive_response_trace_bound_certified
    assert not result.finite_band_diagonal_certified
    assert not result.closed


@pytest.mark.parametrize(
    ("override", "response_closed"),
    (
        ({"same_operator_response_certified": False}, False),
        ({"low_residual_energy_norm_certified": False}, True),
    ),
)
def test_schur_budget_requires_same_operator_and_energy_residual(
    override,
    response_closed,
):
    result = _evaluate(**override)

    assert result.finite_l200_response_certified is response_closed
    assert not result.finite_l200_linear_schur_certified
    assert not result.closed


def test_schur_corrections_include_both_residual_blocks():
    without_low = _evaluate(low_residual_upper=0.0)
    with_low = _evaluate(low_residual_upper=1e-5)

    assert with_low.low_correction_upper > without_low.low_correction_upper
    assert with_low.high_correction_upper > without_low.high_correction_upper


def test_continuum_tail_and_exterior_are_diagnostics_only():
    baseline = _evaluate(
        tail_response_upper=0.0,
        exterior_cross_upper=0.0,
    )
    changed = _evaluate(
        tail_response_upper=0.9,
        exterior_cross_upper=10.0,
    )

    assert changed.schur_determinant_lower == baseline.schur_determinant_lower
    assert changed.spectral_radius_upper == baseline.spectral_radius_upper
    assert changed.low_correction_upper == baseline.low_correction_upper
    assert changed.high_correction_upper == baseline.high_correction_upper
    assert changed.finite_l200_linear_schur_certified


def test_authoritative_prerequisites_fail_closed():
    result = _evaluate(authoritative_source_evaluated=False)

    assert not result.finite_band_diagonal_certified
    assert not result.finite_band_cross_certified
    assert not result.finite_l200_response_certified
    assert not result.finite_l200_linear_schur_certified
    assert not result.closed
    assert not result.continuum_source

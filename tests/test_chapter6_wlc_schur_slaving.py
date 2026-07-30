from __future__ import annotations

from dataclasses import replace
import math

import pytest

from scripts import check_chapter6_wlc_schur_source_slaving as checker
from chromonic.chapter6_wlc_schur_slaving import (
    evaluate_chapter6_wlc_psd_working_ball_target,
    evaluate_chapter6_wlc_schur_slaving_bound,
)


def test_schur_bound_is_exact_two_by_two_positive_inverse() -> None:
    result = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=0.2,
        high_response_bound=0.1,
        cross_response_bound=0.1,
        low_residual_bound=0.01,
        high_residual_bound=0.02,
    )
    determinant = (1.0 - 0.2) * (1.0 - 0.1) - 0.1**2
    expected_low = ((1.0 - 0.1) * 0.01 + 0.1 * 0.02) / determinant
    expected_high = (0.1 * 0.01 + (1.0 - 0.2) * 0.02) / determinant

    assert result.schur_determinant == pytest.approx(determinant)
    assert result.low_correction_bound == pytest.approx(expected_low)
    assert result.high_correction_bound == pytest.approx(expected_high)
    assert result.euclidean_correction_bound == pytest.approx(
        math.hypot(expected_low, expected_high)
    )
    assert result.spectral_radius == pytest.approx(
        0.5 * (0.3 + math.sqrt(0.1**2 + 4.0 * 0.1**2))
    )
    assert result.positive_form_cross_closed
    assert result.conditional_schur_slaving_closed
    assert result.closed


def test_pure_high_residual_improves_the_old_one_block_bound() -> None:
    low = 0.31694369524587468
    high = 0.003327502334483437
    residual = 0.0039611299337343588
    result = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=low,
        high_response_bound=high,
        cross_response_bound=math.sqrt(low * high),
        low_residual_bound=0.0,
        high_residual_bound=residual,
    )

    assert result.schur_determinant == pytest.approx(1.0 - low - high)
    assert result.high_correction_bound == pytest.approx(
        (1.0 - low) * residual / (1.0 - low - high)
    )
    assert result.low_correction_bound == pytest.approx(
        math.sqrt(low * high) * residual / (1.0 - low - high)
    )
    assert result.euclidean_correction_bound < 0.004
    assert result.one_block_correction_bound == pytest.approx(
        residual / (1.0 - low - high)
    )
    assert result.improvement_factor > 1.4


def test_psd_working_ball_target_solves_boundary_analytically() -> None:
    high = 0.07142457545
    residual = 0.0039611299337343588
    radius = 0.07 / 2.0292267479275656
    result = evaluate_chapter6_wlc_psd_working_ball_target(
        high_response_bound=high,
        high_residual_bound=residual,
        working_radius=radius,
    )
    boundary = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=result.maximum_low_response_bound,
        high_response_bound=high,
        cross_response_bound=math.sqrt(
            result.maximum_low_response_bound * high
        ),
        low_residual_bound=0.0,
        high_residual_bound=residual,
    )

    assert boundary.euclidean_correction_bound == pytest.approx(
        radius,
        rel=1e-11,
    )
    assert result.maximum_low_response_bound > 0.89
    assert result.maximum_low_response_bound > (
        result.one_block_maximum_low_response_bound
    )
    assert result.allowable_low_response_improvement > 0.08
    assert result.closed


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"low_response_bound": True}, TypeError),
        ({"high_response_bound": -0.1}, ValueError),
        ({"cross_response_bound": float("nan")}, ValueError),
        ({"low_residual_bound": -0.1}, ValueError),
        ({"high_residual_bound": float("inf")}, ValueError),
        (
            {
                "low_response_bound": 0.8,
                "high_response_bound": 0.8,
                "cross_response_bound": 0.3,
            },
            ValueError,
        ),
        (
            {
                "low_response_bound": 0.2,
                "high_response_bound": 0.1,
                "cross_response_bound": 0.2,
            },
            ValueError,
        ),
    ],
)
def test_schur_bound_rejects_invalid_or_unclosed_inputs(
    arguments,
    error,
) -> None:
    values = {
        "low_response_bound": 0.2,
        "high_response_bound": 0.1,
        "cross_response_bound": 0.1,
        "low_residual_bound": 0.0,
        "high_residual_bound": 0.02,
    }
    values.update(arguments)
    with pytest.raises(error):
        evaluate_chapter6_wlc_schur_slaving_bound(**values)


def test_schur_result_rejects_broad_claim_promotion() -> None:
    result = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=0.2,
        high_response_bound=0.1,
        cross_response_bound=0.1,
        low_residual_bound=0.0,
        high_residual_bound=0.02,
    )

    assert not replace(result, continuum_source=True).closed
    assert not replace(result, continuum_coercivity=True).closed
    assert not replace(result, full_sphere=True).closed
    assert not replace(result, nonzero_p10_base=True).closed
    assert not replace(result, nonzero_p12_plus_base=True).closed


def test_source_slaving_checker_smoke_closes_conditionally() -> None:
    row = checker._smoke_row()

    assert checker._failed_gate(row) is None
    assert checker.main(["--mode", "smoke"], row_evaluator=lambda: row) == 0
    assert row.center_schur_energy_correction_bound < 0.004
    assert row.center_improvement_factor > 1.4
    assert row.maximum_uniform_low_response_bound > 0.89
    assert not row.uniform_low_block_certified
    assert not row.continuum_source


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("uniform_low_block_certified", True),
        ("nonzero_p10_base", True),
        ("nonzero_p12_plus_base", True),
        ("continuum_source", True),
        ("continuum_coercivity", True),
        ("full_sphere", True),
    ],
)
def test_source_slaving_checker_rejects_claim_promotion(
    field,
    value,
) -> None:
    row = checker._smoke_row()

    assert checker._failed_gate(replace(row, **{field: value})) == (
        "claim_boundary"
    )

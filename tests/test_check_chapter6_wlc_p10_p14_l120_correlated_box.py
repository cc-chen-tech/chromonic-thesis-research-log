from __future__ import annotations

from dataclasses import replace

from scripts import (
    check_chapter6_wlc_p10_p14_l120_correlated_box as checker,
)


def test_smoke_rows_close_signed_l120_without_exterior_promotion(capsys):
    result = checker._evaluate_smoke_result()

    assert checker._failed_gate(result, expected_full=False) is None
    assert result.maximum_degree == 120
    assert result.matrix_dimension == 61
    assert result.high_degrees == (10, 12, 14)
    assert result.generator_displacement_upper > 0.0
    assert result.lambda_displacement_upper > 0.0
    assert result.signed_l120_projection_enclosed
    assert all(
        upper < result.mixed_fourth_target
        for upper in result.correlated_frobenius_uppers
    )
    assert not result.projection_exterior_enclosed
    assert not result.matched_l120_plus_p122_certified
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "signed_l120_projection_enclosed=1" in output
    assert "matched_l120_plus_p122_certified=0" in output


def test_checker_rejects_unjustified_matched_certificate():
    result = replace(
        checker._evaluate_smoke_result(),
        matched_l120_plus_p122_certified=True,
    )

    assert checker._failed_gate(
        result,
        expected_full=False,
    ) == "claim_boundary"

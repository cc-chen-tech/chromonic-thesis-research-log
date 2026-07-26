from __future__ import annotations

from dataclasses import replace

from scripts import (
    check_chapter6_wlc_all_degree_c4_matched_l120_p122 as checker,
)


def test_smoke_row_closes_finite_l120_and_structured_p122_tail(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.finite_maximum_degree == 120
    assert row.exterior_minimum_degree == 122
    assert row.high_degrees == tuple(range(16, 241, 2))
    assert row.finite_l120_normalized_c4_upper < row.normalized_c4_target
    assert row.p122_tail_normalized_c4_upper < row.normalized_c4_target
    assert row.finite_l120_fixed_mass_c4_enclosed
    assert row.structured_p122_tail_enclosed
    assert row.finite_and_tail_separately_enclosed
    assert row.quadratic_stationary_candidate_c4_upper < 3.0
    assert row.candidate_total_normalized_c4_upper < row.normalized_c4_target
    assert row.quadratic_legendre_correction_proved
    assert row.length_moment_jet_enclosed
    assert row.directional_schur_at_projected_base_enclosed
    assert row.base_multiplier_shift_bracket_enclosed
    assert 0.0 < row.base_multiplier_shift_upper < 2.0e-7
    assert row.continuum_base_multiplier_shift_transported
    assert row.full_fixed_mass_multiplier_matched
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_l120_fixed_mass_c4_enclosed=1" in output
    assert "structured_p122_tail_enclosed=1" in output
    assert "full_fixed_mass_multiplier_matched=1" in output


def test_checker_rejects_continuum_source_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_checker_rejects_incomplete_high_support():
    row = replace(
        checker._evaluate_smoke_row(),
        high_degrees=tuple(range(16, 239, 2)),
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "configuration"

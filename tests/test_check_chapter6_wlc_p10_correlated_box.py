from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p10_correlated_box as checker


def test_smoke_row_closes_source_adjacent_p10_without_ball_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.p2468_base_cell_enclosed
    assert row.p10_correlated_one_high_tensor_enclosed
    assert row.p10_correlated_frobenius_upper < row.mixed_fourth_target
    assert row.finite_angular_projection_only
    assert not row.omitted_high_coupling_enclosed
    assert not row.p10_full_p2468_ball_enclosed
    assert not row.fixed_mass_tensor_certified
    assert checker.main(["--mode", "smoke"]) == 0
    assert "p10_full_p2468_ball_enclosed=0" in capsys.readouterr().out


def test_checker_rejects_full_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p10_full_p2468_ball_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"

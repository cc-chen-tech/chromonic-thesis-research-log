from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p10_projection_refinement as checker


def test_smoke_refinement_keeps_projection_claim_boundary(capsys):
    rows = checker._evaluate_smoke_rows()

    assert checker._failed_gate(rows, expected_full=False) is None
    assert rows[0].embedded_fourth_frobenius_upper == (
        2.0 * rows[0].fixed_slot_cubic_frobenius_upper
    )
    assert rows[0].finite_angular_projection_only
    assert rows[0].source_center_only
    assert not rows[0].projection_exterior_error_enclosed
    assert not rows[0].full_p2468_ball_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    assert "projection_exterior_error_enclosed=0" in capsys.readouterr().out


def test_refinement_rejects_projection_exterior_promotion():
    row = replace(
        checker._evaluate_smoke_rows()[0],
        projection_exterior_error_enclosed=True,
    )

    assert checker._failed_gate((row,), expected_full=False) == "claim_boundary"

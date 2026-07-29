from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_arb_p2468_box as checker


def test_smoke_row_closes_one_p2468_box_without_ball_promotion():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.p2468_box_cell_enclosed
    assert row.aggregate_length_tail_enclosed
    assert (
        row.infinite_length_sum_certified
        == row.length_cutoff_removed
    )
    assert row.mixed_p8_box_tensor_enclosed
    assert row.mixed_p8_frobenius_upper < row.mixed_fourth_tensor_target
    assert not row.p2468_ball_tensor_tube_enclosed
    assert not row.finite_low_tensor_certified


def test_checker_rejects_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p2468_ball_tensor_tube_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_main_accepts_injected_full_row(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        authoritative_source_evaluated=True,
    )

    assert checker.main(["--mode", "full"], lambda: row) == 0
    output = capsys.readouterr().out
    assert "mixed_p8_box_tensor_enclosed=1" in output
    assert "p2468_ball_tensor_tube_enclosed=0" in output

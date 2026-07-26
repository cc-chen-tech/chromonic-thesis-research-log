from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p16_p18_c2_box as checker


def test_smoke_source_adjacent_c2_box_closes(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.high_degrees == (16, 18)
    assert row.direction_count == 10
    assert row.normalized_c2_upper < row.normalized_c2_target
    assert row.source_adjacent_c2_box_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.uniform_all_degree_c2_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "source_adjacent_c2_box_enclosed=1" in output
    assert "full_p2468_ball_enclosed=0" in output


def test_c2_box_checker_rejects_full_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p2468_ball_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

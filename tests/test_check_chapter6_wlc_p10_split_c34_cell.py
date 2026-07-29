from __future__ import annotations

from scripts import check_chapter6_wlc_p10_split_c34_cell as checker


def test_smoke_row_closes_only_the_finite_p10_split_blocks():
    row = checker._evaluate_smoke_row()

    assert row.p10_block_counts == (1, 2, 3)
    assert row.c3_p10_block_normalized_uppers == (100.0, 200.0, 300.0)
    assert row.c4_p10_block_normalized_uppers == (
        400.0,
        500.0,
        600.0,
        700.0,
    )
    assert row.c3_split_budget.closed
    assert row.c4_split_budget.closed
    assert row.finite_p10_split_c34_cell_enclosed
    assert not row.p122_mixed_exterior_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed


def test_smoke_cli_reports_closed_finite_cell(capsys):
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_p10_split_c34_cell_enclosed=1" in output
    assert "p122_mixed_exterior_enclosed=0" in output
    assert "check=passed: finite P10 split C3/C4 cell enclosed" in output

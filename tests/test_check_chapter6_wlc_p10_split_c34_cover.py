from __future__ import annotations

from scripts import check_chapter6_wlc_p10_split_c34_cover as checker


def test_smoke_row_closes_all_finite_p10_split_leaves():
    row = checker._evaluate_smoke_row()

    assert row.source_leaf_count == 478
    assert row.enclosed_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.maximum_c3_combined_sector_upper < row.mixed_fourth_target
    assert row.maximum_c4_combined_sector_upper < row.mixed_fourth_target
    assert row.full_p2468_ball_finite_p10_split_c34_enclosed
    assert not row.p122_mixed_exterior_enclosed
    assert not row.continuum_source_enclosed


def test_smoke_cli_reports_finite_cover_boundary(capsys):
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_finite_p10_split_c34_enclosed=1" in output
    assert "p122_mixed_exterior_enclosed=0" in output
    assert "check=passed: finite P10 split C3/C4 P2468 cover enclosed" in output

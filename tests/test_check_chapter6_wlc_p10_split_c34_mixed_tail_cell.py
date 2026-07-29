from scripts import (
    check_chapter6_wlc_p10_split_c34_mixed_tail_cell as checker,
)


def test_smoke_row_closes_only_the_mixed_exterior_cell(capsys):
    row = checker._evaluate_smoke_row()

    assert row.p10_plus_multiplier_path_enclosed
    assert row.every_bivariate_tail_enclosed
    assert row.every_bivariate_schur_enclosed
    assert row.p122_mixed_exterior_enclosed
    assert len(row.exterior_c2_p10_block_uppers) == 2
    assert row.c2_exterior_budget.closed
    assert row.c3_complete_budget.closed
    assert row.c4_complete_budget.closed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker._failed_gate(row, expected_full=False) is None

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "p122_mixed_exterior_enclosed=1" in output
    assert "full_p2468_ball_enclosed=0" in output
    assert "check=passed" in output

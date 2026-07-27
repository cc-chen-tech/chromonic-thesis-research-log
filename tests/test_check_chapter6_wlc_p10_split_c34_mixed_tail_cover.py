from scripts import (
    check_chapter6_wlc_p10_split_c34_mixed_tail_cover as checker,
)


def test_smoke_cover_closes_only_the_p10_split_p2468_sector(capsys):
    row = checker._evaluate_smoke_row()

    assert row.source_leaf_count == 478
    assert row.enclosed_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.p122_mixed_exterior_enclosed
    assert row.p10_split_p2468_cover_enclosed
    assert row.maximum_c2_exterior_combined_upper > 0.0
    assert row.maximum_c2_exterior_leaf_id
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker._failed_gate(row, expected_full=False) is None

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "maximum_c2_exterior_combined_upper=" in output
    assert "p10_split_p2468_cover_enclosed=1" in output
    assert "full_p2468_ball_enclosed=0" in output
    assert "check=passed" in output

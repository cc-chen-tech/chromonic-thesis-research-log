from __future__ import annotations

from scripts import (
    check_chapter6_wlc_p16_p120_projection_batch as checker,
)


def test_smoke_batch_sums_p16_through_p120_without_tail_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.high_degree_minimum == 16
    assert row.high_degree_maximum == 120
    assert row.high_degree_count == 53
    assert row.finite_projection_sector_certified
    assert not row.projection_exterior_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_projection_sector_certified=1" in output
    assert "projection_exterior_enclosed=0" in output

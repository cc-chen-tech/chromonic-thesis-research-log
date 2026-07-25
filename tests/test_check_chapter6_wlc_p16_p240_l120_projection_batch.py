from __future__ import annotations

from scripts import (
    check_chapter6_wlc_p16_p240_l120_projection_batch as checker,
)


def test_smoke_batch_closes_finite_l120_through_gaunt_limit(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.projection_maximum_degree == 120
    assert row.high_degree_minimum == 16
    assert row.high_degree_maximum == 240
    assert row.high_degree_count == 113
    assert row.every_mode_enclosed
    assert row.finite_l120_p16_p240_sector_certified
    assert row.finite_l120_tail_vanishes_above_p240
    assert not row.exterior_p16_plus_sector_enclosed
    assert not row.complete_p16_plus_sector_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_l120_p16_p240_sector_certified=1" in output
    assert "finite_l120_tail_vanishes_above_p240=1" in output

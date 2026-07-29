from __future__ import annotations

from dataclasses import replace

from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_symmetric_fourth_frame,
)
from scripts import check_chapter6_wlc_p16_multihigh_fiber as checker


def test_five_dimensional_frame_contains_the_p16_axis_node():
    frame = chapter6_symmetric_fourth_frame(5)

    assert (0, 0, 0, 0, 4) in frame.directions


def test_smoke_fiber_encloses_every_p16_multiplicity(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.p16_fiber_cover_closed
    assert row.every_multihigh_fiber_sector_enclosed
    assert row.every_p16_normalized_target_met
    assert not row.full_p2468_p16_ball_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "every_multihigh_fiber_sector_enclosed=1" in output
    assert "every_p16_normalized_target_met=1" in output
    assert "full_p2468_p16_ball_enclosed=0" in output


def test_fiber_checker_rejects_continuum_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p16_multihigh_center as checker


def test_smoke_center_separates_every_p16_multiplicity(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.exactly_one_p16_frobenius_upper > row.exactly_two_p16_frobenius_upper
    assert row.exactly_two_p16_frobenius_upper > row.exactly_three_p16_frobenius_upper
    assert row.exactly_three_p16_frobenius_upper > row.exactly_four_p16_frobenius_upper
    assert row.every_multihigh_center_sector_enclosed
    assert not row.p2468_p16_ball_tensor_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "every_multihigh_center_sector_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_center_checker_rejects_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        p2468_p16_ball_tensor_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_complete_p16_plus_ledger as checker


def test_authoritative_ledger_closes_complete_one_high_p16_plus(capsys):
    row = checker._evaluate_authoritative_ledger()

    assert checker._failed_gate(row) is None
    assert row.complete.closed
    assert row.complete.complete_sector_certified
    assert row.complete.complete_frobenius_upper < row.complete.mixed_fourth_target
    assert not row.complete.full_p2468_ball_enclosed
    assert not row.complete.continuum_source_enclosed
    assert checker.main() == 0
    output = capsys.readouterr().out
    assert "complete_p16_plus_sector_certified=1" in output
    assert "continuum_source_enclosed=0" in output


def test_ledger_fails_closed_if_finite_provenance_is_missing():
    row = replace(
        checker._evaluate_authoritative_ledger(),
        finite_l120_p16_p240_certificate_replayed=False,
    )

    assert checker._failed_gate(row) == "provenance"

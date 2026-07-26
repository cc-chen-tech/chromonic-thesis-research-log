from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_c2_source_schur_jets as checker


def test_source_schur_jet_smoke_closes_without_transport_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_schur_quartet_jets_enclosed
    assert not row.marked_schur_jet_transport_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "source_schur_quartet_jets_enclosed=1" in output
    assert "marked_schur_jet_transport_enclosed=0" in output


def test_source_schur_jet_checker_rejects_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        marked_schur_jet_transport_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

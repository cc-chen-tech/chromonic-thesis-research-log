from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_c2_centered_embedding as checker


def test_centered_embedding_smoke_closes_without_transport_promotion(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.centered_generator_embedding_enclosed
    assert not row.uniform_p16_p18_c2_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "centered_generator_embedding_enclosed=1" in output
    assert "uniform_p16_p18_c2_enclosed=0" in output


def test_centered_embedding_checker_rejects_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        uniform_p16_p18_c2_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

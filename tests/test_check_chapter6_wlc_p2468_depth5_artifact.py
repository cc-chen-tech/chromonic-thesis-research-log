from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p2468_depth5_artifact as checker


def test_depth5_artifact_ledger_closes(capsys):
    row = checker._evaluate_artifact_row()

    assert checker._failed_gate(row) is None
    assert row.checkpoint_line_count == 547
    assert row.retained_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.uniform_remaining_transverse_allowance > 0.0
    assert row.p2468_ball_tensor_tube_enclosed
    assert row.current_transport_gate_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main([]) == 0
    output = capsys.readouterr().out
    assert "checkpoint_sha256_verified=1" in output
    assert "current_transport_gate_enclosed=1" in output


def test_depth5_artifact_rejects_continuum_claim_promotion():
    row = replace(
        checker._evaluate_artifact_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row) == "claim_boundary"

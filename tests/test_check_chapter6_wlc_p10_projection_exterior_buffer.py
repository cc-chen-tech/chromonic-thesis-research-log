from __future__ import annotations

from dataclasses import replace

from scripts import (
    check_chapter6_wlc_p10_projection_exterior_buffer as checker,
)


def test_smoke_buffer_closes_only_for_truncated_source(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.infinite_angular_tail_for_truncated_source_enclosed
    assert row.p10_projection_exterior_budget_positive
    assert row.source_truncated_at_degree60
    assert not row.structured_source_tail_coupling_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    assert "structured_source_tail_coupling_enclosed=0" in (
        capsys.readouterr().out
    )


def test_buffer_rejects_continuum_source_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        structured_source_tail_coupling_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

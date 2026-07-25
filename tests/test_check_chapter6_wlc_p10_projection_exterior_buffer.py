from __future__ import annotations

from dataclasses import replace

from scripts import (
    check_chapter6_wlc_p10_projection_exterior_buffer as checker,
)


def test_smoke_buffer_closes_conditional_stationary_source_tail(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.conditional_stationary_source_angular_tail_enclosed
    assert row.p10_projection_exterior_budget_positive
    assert row.projected_source_maximum_degree == 60
    assert row.structured_source_tail_coupling_enclosed
    assert not row.combined_p10_budget_certified
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    assert "structured_source_tail_coupling_enclosed=1" in (
        capsys.readouterr().out
    )


def test_buffer_rejects_continuum_source_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

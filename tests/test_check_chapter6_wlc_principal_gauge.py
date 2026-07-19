from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_principal_gauge as checker


def test_smoke_row_closes_gauge_but_not_fixed_mass_tensor():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.principal_gauge_identity_closed
    assert row.uniform_angular_gap_positive
    assert not row.fixed_mass_tensor_certified


def test_checker_rejects_tensor_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        fixed_mass_tensor_certified=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_main_accepts_injected_full_row(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        authoritative_source_evaluated=True,
    )

    assert checker.main(["--mode", "full"], lambda: row) == 0
    assert "fixed_mass_tensor_certified=0" in capsys.readouterr().out

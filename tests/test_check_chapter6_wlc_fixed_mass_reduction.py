from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_fixed_mass_reduction as checker


def test_smoke_row_closes_only_the_nondecaying_source_budget():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_reduced_multiplier_diagnostic
    assert row.nondecaying_budget_positive
    assert 758.0 < row.remaining_transverse_allowance < 759.0
    assert not row.uniform_reduced_multiplier_enclosed
    assert not row.transverse_semigroup_certified
    assert not row.fixed_mass_tensor_certified


def test_gate_rejects_promotion_beyond_the_source_diagnostic():
    row = replace(
        checker._evaluate_smoke_row(),
        fixed_mass_tensor_certified=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

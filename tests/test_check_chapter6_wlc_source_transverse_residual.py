from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_source_transverse_residual as checker


def test_smoke_row_is_a_source_diagnostic_not_a_uniform_certificate():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_transverse_residual_diagnostic
    assert row.transverse_residual_frobenius_upper > 0.0
    assert not row.source_transverse_residual_certified
    assert not row.transverse_semigroup_certified
    assert not row.fixed_mass_tensor_certified
    assert not row.continuum_source_enclosed


def test_gate_rejects_promotion_of_binary64_source_decomposition():
    row = replace(
        checker._evaluate_smoke_row(),
        transverse_semigroup_certified=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

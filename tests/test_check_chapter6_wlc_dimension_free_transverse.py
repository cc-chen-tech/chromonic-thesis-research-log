from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_dimension_free_transverse as checker


def test_generic_dimension_free_bound_is_rigorous_but_exhausts_budget(capsys):
    row = checker._evaluate_row()

    assert row.dimension_free_semigroup_bound_closed
    assert row.transverse_fourth_charge > row.remaining_transverse_allowance
    assert not row.independent_transverse_budget_positive
    assert not row.transverse_semigroup_certified
    assert not row.fixed_mass_tensor_certified
    assert checker.main() == 0
    assert "proof_route=generic_absolute_bound_excluded" in (
        capsys.readouterr().out
    )


def test_checker_rejects_false_budget_promotion():
    row = replace(
        checker._evaluate_row(),
        independent_transverse_budget_positive=True,
    )

    assert checker._failed_gate(row) == "budget_classification"

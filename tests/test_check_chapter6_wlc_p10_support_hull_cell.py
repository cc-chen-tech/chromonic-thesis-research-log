from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p10_support_hull_cell as checker


def test_smoke_cell_closes_only_the_support_hull_p10_budget(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.support_group_count == 6
    assert row.support_group_sizes == (3, 6, 1, 1, 6, 3)
    assert row.complete_p10_frobenius_upper < row.p10_acceptance_ceiling
    assert (
        row.complete_p10_plus_p12_diagnostic_upper
        < row.mixed_fourth_target
    )
    assert row.p10_support_hull_leaf_enclosed
    assert row.p10_acceptance_ceiling_met
    assert not row.complete_p10_plus_c1_enclosed
    assert not row.nonzero_p10_base_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert not row.full_sphere_enclosed

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "p10_support_hull_leaf_enclosed=1" in output
    assert "complete_p10_plus_c1_enclosed=0" in output
    assert "full_sphere_enclosed=0" in output


def test_checker_rejects_every_broad_claim_promotion():
    base = checker._evaluate_smoke_row()

    for field in (
        "complete_p10_plus_c1_enclosed",
        "nonzero_p10_base_enclosed",
        "continuum_source_enclosed",
        "continuum_coercivity",
        "full_sphere_enclosed",
    ):
        row = replace(base, **{field: True})
        assert checker._failed_gate(
            row,
            expected_full=False,
        ) == "claim_boundary"


def test_checker_rejects_a_p10_bound_above_the_sharp_ceiling():
    base = checker._evaluate_smoke_row()
    target = 1001.0
    row = replace(
        base,
        mixed_fourth_target=target,
        p10_acceptance_ceiling=checker._p10_acceptance_ceiling(
            target,
            base.p12_plus_companion_frobenius_upper,
        ),
        p10_acceptance_ceiling_met=False,
        p10_support_hull_leaf_enclosed=False,
        status="chapter6_p10_support_hull_cell_open",
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "support_hull_budget"


def test_checker_recomputes_derived_bounds_before_accepting_a_row():
    base = checker._evaluate_smoke_row()

    for field, value in (
        ("complete_p10_frobenius_upper", 149.0),
        ("p10_acceptance_ceiling", base.p10_acceptance_ceiling + 1.0),
        (
            "complete_p10_plus_p12_diagnostic_upper",
            base.complete_p10_plus_p12_diagnostic_upper - 1.0,
        ),
    ):
        row = replace(base, **{field: value})
        assert checker._failed_gate(
            row,
            expected_full=False,
        ) == "derived_bounds"

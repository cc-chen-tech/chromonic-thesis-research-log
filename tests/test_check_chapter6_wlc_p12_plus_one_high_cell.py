from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p12_plus_one_high_cell as checker


def test_smoke_cell_closes_only_the_p12_plus_one_high_sector(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.finite_minimum_degree == 12
    assert row.finite_maximum_degree == 120
    assert row.finite_degree_count == 55
    assert row.tail_minimum_degree == 122
    assert row.finite_band_frobenius_upper > 0.0
    assert row.insertion_degree_tail_frobenius_upper > 0.0
    assert row.complete_frobenius_upper < row.mixed_fourth_target
    assert row.every_finite_degree_enclosed
    assert row.insertion_degree_tail_enclosed
    assert row.p12_plus_one_high_sector_enclosed
    assert not row.nonzero_high_base_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert not row.full_sphere_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "p12_plus_one_high_sector_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_cell_rejects_broad_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_support_hull_strategy_is_explicit_in_cell_evidence(capsys):
    row = checker._evaluate_smoke_row(finite_hull_strategy="support-6")

    assert row.finite_hull_strategy == "support-6"
    assert row.finite_hull_group_count == 6
    assert row.finite_hull_group_sizes == (3, 6, 1, 1, 6, 3)
    assert checker._failed_gate(row, expected_full=False) is None
    assert checker.main(
        [
            "--mode",
            "smoke",
            "--finite-hull-strategy",
            "support-6",
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "finite_hull_strategy=support-6" in output
    assert "finite_hull_group_count=6" in output


def test_cell_rejects_inconsistent_hull_metadata():
    row = replace(
        checker._evaluate_smoke_row(finite_hull_strategy="support-6"),
        finite_hull_group_sizes=(10, 10),
    )

    assert checker._failed_gate(row, expected_full=False) == "source"

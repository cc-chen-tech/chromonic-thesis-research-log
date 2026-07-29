from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_all_degree_c2_hull as checker


def test_all_degree_c2_hull_smoke_closes_finite_cell_only(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.high_degrees == tuple(range(16, 121, 2))
    assert row.minimum_high_degree == 16
    assert row.maximum_explicit_degree == 120
    assert row.gaunt_selection_limit == 120
    assert row.gaunt_selection_tail_zero
    assert row.every_normalized_direction_enclosed
    assert row.normalized_direction_hull_enclosed
    assert row.correlated_common_paths_enclosed
    assert row.two_high_quadratic_tensor_enclosed
    assert row.normalized_c2_upper < row.normalized_c2_target
    assert row.finite_all_degree_c2_cell_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_all_degree_c2_cell_enclosed=1" in output
    assert "full_p2468_ball_enclosed=0" in output
    assert "continuum_source_enclosed=0" in output


def test_all_degree_c2_hull_checker_rejects_claim_boundary_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_all_degree_c2_hull_checker_rejects_incomplete_degree_range():
    row = replace(
        checker._evaluate_smoke_row(),
        high_degrees=tuple(range(16, 119, 2)),
    )

    assert checker._failed_gate(row, expected_full=False) == "hull"

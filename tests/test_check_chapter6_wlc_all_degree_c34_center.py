from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_all_degree_c34_center as checker


def test_all_degree_c34_center_smoke_closes_only_source_point(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.high_degrees == tuple(range(16, 121, 2))
    assert row.c3_low_component_uppers == (2.21, 0.56, 0.23, 0.11)
    assert row.normalized_c3_upper < row.normalized_c3_target
    assert row.normalized_c4_upper < row.normalized_c4_target
    assert row.finite_all_degree_c3_source_enclosed
    assert row.finite_all_degree_c4_source_enclosed
    assert row.finite_all_degree_c34_source_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_all_degree_c34_source_enclosed=1" in output
    assert "full_p2468_ball_enclosed=0" in output


def test_all_degree_c34_center_rejects_claim_boundary_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p2468_ball_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_all_degree_c34_center_rejects_failed_c3_budget():
    row = replace(
        checker._evaluate_smoke_row(),
        normalized_c3_upper=20_000.0,
    )

    assert checker._failed_gate(row, expected_full=False) == "c34_budget"

from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_all_degree_c34_cell as checker


def test_all_degree_c34_cell_smoke_closes_only_one_leaf(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.high_degrees == tuple(range(16, 121, 2))
    assert row.p2468_base_cell_enclosed
    assert row.normalized_c3_upper < row.normalized_c3_target
    assert row.normalized_c4_upper < row.normalized_c4_target
    assert row.fixed_mass_spectral_gap_lower > 0.0
    assert row.mass_susceptibility_lower > 0.0
    assert len(row.c4_multiplier_coefficient_uppers) == 4
    assert all(value > 0.0 for value in row.c4_multiplier_coefficient_uppers)
    assert row.finite_all_degree_c34_cell_enclosed
    assert not row.full_p2468_ball_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_all_degree_c34_cell_enclosed=1" in output
    assert "full_p2468_ball_enclosed=0" in output


def test_all_degree_c34_cell_rejects_ball_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p2468_ball_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

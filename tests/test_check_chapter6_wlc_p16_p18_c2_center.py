from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p16_p18_c2_center as checker


def test_smoke_cross_degree_c2_center_closes(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.high_degrees == (16, 18)
    assert row.common_frame_dimension == 5
    assert row.direction_count == 35
    assert row.selected_low_pair_component_count == 10
    assert row.normalized_c2_upper < row.normalized_c2_target
    assert row.cross_degree_c2_center_enclosed
    assert not row.uniform_all_degree_c2_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "normalized_c2_upper=" in output
    assert "uniform_all_degree_c2_enclosed=0" in output


def test_cross_degree_checker_rejects_uniform_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        uniform_all_degree_c2_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"

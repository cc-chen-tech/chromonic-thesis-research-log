from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_all_degree_c4_p122_tail as checker


def test_smoke_row_closes_only_projected_multiplier_tail(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.projected_maximum_degree == 60
    assert row.buffer_maximum_degree == 120
    assert row.exterior_minimum_degree == 122
    assert row.high_multiplicity == 4
    assert row.normalized_block_operator_upper == 4.0
    assert row.p122_tail_normalized_c4_upper < row.normalized_c4_target
    assert row.p122_tail_margin_factor > 1.0
    assert row.normalized_block_operator_envelope_enclosed
    assert row.p122_tail_paths_enclosed
    assert row.projected_multiplier_path_tail_enclosed
    assert not row.matched_l120_fixed_mass_c4_enclosed
    assert not row.full_fixed_mass_multiplier_matched
    assert not row.full_p2468_ball_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "projected_multiplier_path_tail_enclosed=1" in output
    assert "full_fixed_mass_multiplier_matched=0" in output
    assert "full_p16_plus_multihigh_sector_enclosed=0" in output
    assert "continuum_source_enclosed=0" in output


def test_checker_rejects_full_multiplier_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_fixed_mass_multiplier_matched=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_checker_rejects_tail_over_budget():
    row = replace(
        checker._evaluate_smoke_row(),
        p122_tail_normalized_c4_upper=50_000.0,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "tail_budget"


def test_checker_rejects_multihigh_sector_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p16_plus_multihigh_sector_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"

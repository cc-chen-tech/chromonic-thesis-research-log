from dataclasses import replace

from scripts import check_chapter6_wlc_all_degree_c4_p2468_tail as checker


def test_smoke_row_closes_p2468_fixed_mass_tail_but_not_source(capsys):
    assert checker.main(["--mode", "smoke"]) == 0

    row = checker._evaluate_smoke_row()
    assert row.source_leaf_count == row.enclosed_leaf_count == 478
    assert row.minimum_spectral_gap_lower > 0.0
    assert row.minimum_fixed_mass_spectral_gap_lower > 0.0
    assert row.minimum_mass_susceptibility_lower > 0.0
    assert len(row.multiplier_coefficient_absolute_uppers) == 4
    assert row.finite_plus_tail_normalized_c4_upper < row.normalized_c4_target
    assert len(row.generator_coefficient_norm_uppers) == 4
    assert row.scalar_length_moment_majorant_enclosed
    assert row.base_multiplier_shift_upper > 0.0
    assert row.schur_normalized_c4_correction_upper > 0.0
    assert row.p122_tail_fixed_mass_c2_upper < row.normalized_c2_target
    assert row.fixed_mass_total_normalized_c3_upper < row.normalized_c3_target
    assert row.fixed_mass_total_normalized_c4_upper < row.normalized_c4_target
    assert row.p122_tail_fixed_mass_c2_enclosed
    assert row.full_p2468_ball_fixed_mass_c3_enclosed
    assert row.full_p2468_ball_projected_multiplier_c4_enclosed
    assert row.full_fixed_mass_multiplier_matched
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity

    output = capsys.readouterr().out
    assert "p122_tail_fixed_mass_c2_upper=" in output
    assert "fixed_mass_total_normalized_c3_upper=" in output
    assert "p122_tail_fixed_mass_c2_enclosed=1" in output
    assert "full_p2468_ball_fixed_mass_c3_enclosed=1" in output
    assert "full_p2468_ball_projected_multiplier_c4_enclosed=1" in output
    assert "full_fixed_mass_multiplier_matched=1" in output
    assert "continuum_source_enclosed=0" in output


def test_p2468_tail_checker_rejects_continuum_source_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_p2468_tail_checker_requires_fixed_mass_schur_closure():
    row = replace(
        checker._evaluate_smoke_row(),
        fixed_mass_schur_correction_enclosed=False,
        full_fixed_mass_multiplier_matched=False,
    )

    assert checker._failed_gate(row, expected_full=False) == "tail_budget"

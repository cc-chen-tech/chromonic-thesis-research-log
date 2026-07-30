from __future__ import annotations

from dataclasses import replace

from scripts import (
    check_chapter6_wlc_all_degree_c4_matched_l120_p122 as checker,
)


def test_symmetric_base_shift_generator_contains_both_residual_signs():
    from flint import arb, arb_mat

    base = arb_mat(1, 1)
    base[0, 0] = arb(2)
    direction = arb_mat(1, 1)
    direction[0, 0] = arb(3)

    shifted = checker._base_shifted_generator_blocks(
        (base, direction),
        0.125,
    )

    assert shifted[0][0, 0].contains(2.0 - 0.125)
    assert shifted[0][0, 0].contains(2.0 + 0.125)
    assert shifted[1][0, 0].contains(3.0)


def test_complete_shifted_residual_includes_finite_and_tail_parts():
    from flint import arb

    residual = checker._complete_shifted_mass_residual_uppers(
        finite_residual_balls=(
            arb("0.1 +/- 0.01"),
            arb("-0.2 +/- 0.02"),
            arb("0.3 +/- 0.03"),
            arb("-0.4 +/- 0.04"),
        ),
        tail_residual_absolute_uppers=(0.0, 1.0, 2.0, 3.0, 4.0),
    )

    assert residual[0] == 0.0
    assert residual[1] > 1.11
    assert residual[2] > 2.22
    assert residual[3] > 3.33
    assert residual[4] > 4.44


def test_third_length_moment_bound_uses_transported_gap():
    unshifted = checker._third_length_moment_upper(
        activity_prefactor=0.8,
        spectral_gap_lower=0.7,
    )
    shifted = checker._third_length_moment_upper(
        activity_prefactor=0.8,
        spectral_gap_lower=0.7 - 1.0e-4,
    )

    assert shifted > unshifted > 0.0


def test_projected_lambda_displacement_charges_negative_newton_shift():
    from flint import arb

    displacement = checker._arb_scalar_displacement_upper(
        arb("1.0 +/- 0.2"),
        1.0,
    )
    charged = checker._base_comparison_over_symmetric_shift(
        ((-2.0, 0.0), (0.0, -3.0)),
        displacement,
    )

    assert displacement > 0.2
    assert charged[0, 0] > -1.8
    assert charged[1, 1] > -2.8


def test_projected_source_cross_receives_complete_lambda_displacement():
    from flint import arb

    seen = {}

    def evaluator(root, **kwargs):
        seen["root"] = root
        seen.update(kwargs)
        return ("source-cross",)

    result = checker._projected_source_cross_data(
        root="root",
        projected_spectral_gap_lower=0.4,
        projected_lambda_ball=arb("1.0 +/- 0.2"),
        source_lambda=1.0,
        source_cross_evaluator=evaluator,
    )

    assert result == ("source-cross",)
    assert seen["root"] == "root"
    assert seen["projected_spectral_gap_lower"] == 0.4
    assert seen["generator_displacement_upper"] == 0.0
    assert seen["lambda_displacement_upper"] > 0.2


def test_smoke_row_closes_finite_l120_and_structured_p122_tail(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.finite_maximum_degree == 120
    assert row.exterior_minimum_degree == 122
    assert row.high_degrees == tuple(range(16, 241, 2))
    assert row.finite_l120_normalized_c4_upper < row.normalized_c4_target
    assert row.p122_tail_normalized_c4_upper < row.normalized_c4_target
    assert row.finite_l120_fixed_mass_c4_enclosed
    assert row.structured_p122_tail_enclosed
    assert row.finite_and_tail_separately_enclosed
    assert row.quadratic_stationary_candidate_c4_upper < 150.0
    assert row.candidate_total_normalized_c4_upper < row.normalized_c4_target
    assert row.quadratic_legendre_correction_proved
    assert row.length_moment_jet_enclosed
    assert row.directional_schur_at_shifted_base_enclosed
    assert row.base_multiplier_shift_bracket_enclosed
    assert row.two_sided_base_multiplier_bracket_enclosed
    assert row.complete_shifted_mass_residual_jet_enclosed
    assert len(row.shifted_total_mass_residual_coefficient_uppers) == 5
    assert row.shifted_total_mass_residual_coefficient_uppers[0] == 0.0
    assert (
        row.shifted_total_mass_residual_coefficient_uppers[1]
        > row.mass_tail_coefficient_uppers[1]
    )
    assert 0.0 < row.base_multiplier_shift_upper < 2.0e-7
    assert row.structured_tail_base_multiplier_shift_transported
    assert row.full_fixed_mass_multiplier_matched
    assert not row.full_p2468_ball_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_l120_fixed_mass_c4_enclosed=1" in output
    assert "structured_p122_tail_enclosed=1" in output
    assert "full_fixed_mass_multiplier_matched=1" in output


def test_checker_rejects_continuum_source_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_source_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_checker_rejects_full_p16_plus_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p16_plus_multihigh_sector_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"


def test_checker_rejects_one_sided_base_multiplier_bracket():
    row = replace(
        checker._evaluate_smoke_row(),
        two_sided_base_multiplier_bracket_enclosed=False,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "c4_budget"


def test_checker_rejects_missing_shifted_finite_mass_residuals():
    row = replace(
        checker._evaluate_smoke_row(),
        complete_shifted_mass_residual_jet_enclosed=False,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "c4_budget"


def test_checker_rejects_incomplete_high_support():
    row = replace(
        checker._evaluate_smoke_row(),
        high_degrees=tuple(range(16, 239, 2)),
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "configuration"

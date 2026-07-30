from dataclasses import replace

import pytest

from scripts import check_chapter5_wlc_arb_p2_l400 as checker


def test_l400_arb_p2_smoke_row_closes_only_the_diagonal_gate():
    row = checker._evaluate_smoke_row()

    assert row.maximum_degree == 400
    assert row.length_cutoff == 180
    assert row.normalized_fourth_upper == pytest.approx(
        2.7770587895065546
    )
    assert row.p2_variation_charge == pytest.approx(
        0.06146829074735369
    )
    assert row.remaining_trial_allowance > 0.035
    assert row.arb_p2_jet_closed
    assert row.p2_diagonal_target_positive
    assert not row.authoritative_source_evaluated
    assert not row.full_low_variation_certified
    assert not row.continuum_source_enclosed
    assert checker._failed_gate(row, expected_full=False) is None


def test_l400_arb_p2_checker_rejects_target_violation():
    row = replace(
        checker._evaluate_smoke_row(),
        normalized_fourth_upper=5.0,
        diagonal_fourth_upper_bound=5.0,
        p2_variation_charge=(
            checker.POLARIZATION_CONSTANT
            * 5.0
            * checker.WORKING_ENERGY_RADIUS
        ),
        remaining_trial_allowance=(
            checker.LOW_VARIATION_TRIAL
            - checker.POLARIZATION_CONSTANT
            * 5.0
            * checker.WORKING_ENERGY_RADIUS
        ),
        p2_diagonal_target_positive=False,
    )

    assert checker._failed_gate(row, expected_full=False) == "p2_target"


def test_l400_arb_p2_checker_prints_fail_closed_claim_boundary(capsys):
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out

    assert "p2_diagonal_target_positive=true" in output
    assert "full_low_variation_certified=false" in output
    assert "continuum_source_enclosed=false" in output
    assert "continuum_coercivity=false" in output

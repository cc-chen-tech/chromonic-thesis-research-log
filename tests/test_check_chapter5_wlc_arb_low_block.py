from dataclasses import replace

import pytest

from scripts.check_chapter5_wlc_arb_low_block import (
    Chapter5WLCArbLowBlockRow,
    main,
)


def _row() -> Chapter5WLCArbLowBlockRow:
    energy_radius = 0.02075
    diagonal_upper = 1.73
    diagonal_charge = diagonal_upper * energy_radius
    polarization = 10.666666666666666
    polarized_charge = polarization * diagonal_charge
    allowance = 0.05656
    return Chapter5WLCArbLowBlockRow(
        maximum_degree=200,
        length_cutoff=200,
        precision_bits=128,
        root_max_abs_residual=3.2e-12,
        working_field_radius=0.04,
        working_energy_radius=energy_radius,
        low_variation_allowance=allowance,
        normalized_fourth_lower=1.57,
        normalized_fourth_upper=1.73,
        diagonal_fourth_upper_bound=diagonal_upper,
        diagonal_variation_charge=diagonal_charge,
        polarization_constant=polarization,
        polarized_variation_charge=polarized_charge,
        remaining_diagonal_allowance=allowance - diagonal_charge,
        remaining_polarized_allowance=allowance - polarized_charge,
        authoritative_source_evaluated=False,
        arb_fixed_mass_jet_closed=True,
        p2_diagonal_enclosed=True,
        p2_diagonal_budget_positive=True,
        generic_polarization_budget_positive=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="p2_diagonal_closed_generic_polarization_insufficient",
    )


def test_arb_low_block_checker_records_diagonal_success_and_tensor_failure(capsys):
    exit_code = main([], row_evaluator=lambda full: _row())
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "p2_diagonal_budget_positive=true" in output
    assert "generic_polarization_budget_positive=false" in output
    assert "finite_low_tensor_certified=false" in output
    assert "continuum_source_enclosed=false" in output
    assert (
        "check=passed: P2 diagonal enclosed; generic tensor route insufficient"
        in output
    )


def test_arb_low_block_checker_fails_if_diagonal_budget_is_not_positive(capsys):
    row = replace(
        _row(),
        low_variation_allowance=0.03,
        remaining_diagonal_allowance=0.03 - _row().diagonal_variation_charge,
        remaining_polarized_allowance=0.03 - _row().polarized_variation_charge,
        p2_diagonal_budget_positive=False,
        status="p2_diagonal_budget_not_closed",
    )

    exit_code = main([], row_evaluator=lambda full: row)
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "first_failed_gate=p2_diagonal" in output


def test_arb_low_block_checker_rejects_continuum_claim_promotion(capsys):
    row = replace(_row(), continuum_source_enclosed=True)

    exit_code = main([], row_evaluator=lambda full: row)
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "first_failed_gate=claim_boundary" in output


def test_arb_low_block_checker_rejects_unknown_options():
    with pytest.raises(SystemExit):
        main(["--not-a-real-option"])

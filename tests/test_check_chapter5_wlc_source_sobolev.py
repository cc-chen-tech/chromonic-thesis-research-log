from dataclasses import replace

import pytest

from scripts.check_chapter5_wlc_source_sobolev import (
    Chapter5WLCSourceSobolevRow,
    main,
)


def _row(*, finite_target_open: bool = True) -> Chapter5WLCSourceSobolevRow:
    candidate = 0.0286 if finite_target_open else 0.05
    return Chapter5WLCSourceSobolevRow(
        maximum_degree=200,
        root_max_abs_residual=3.2e-12,
        spectral_decay_rate=0.1593,
        normalized_gradient_bound=1653.9,
        energy_residual_bound=0.00617,
        candidate_field_error_bound=candidate,
        occupation_radius_lower_bound=0.1258,
        working_radius=0.04,
        low_response_bound=0.5756,
        high_response_on_ball=0.0709,
        low_response_variation_budget=0.0565,
        root_converged=True,
        authoritative_source_evaluated=False,
        reference_transfer_enclosed=True,
        gradient_envelope_closed=True,
        source_specific_residual_closed=True,
        sobolev_budget_closed=True,
        occupation_radius_closed=True,
        candidate_radius_subordinate=finite_target_open,
        finite_target_open=finite_target_open,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="finite_target_open" if finite_target_open else "finite_target_closed",
    )


def test_source_sobolev_checker_accepts_finite_target_without_continuum_promotion(
    capsys,
):
    exit_code = main([], rows_evaluator=lambda full: (_row(),))
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "finite_target_open=true" in output
    assert "finite_low_block_certified=false" in output
    assert "continuum_source_enclosed=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed: Chapter 5 source Sobolev finite target open" in output


def test_source_sobolev_checker_fails_closed_when_target_is_not_open(capsys):
    exit_code = main([], rows_evaluator=lambda full: (_row(finite_target_open=False),))
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "first_failed_gate=finite_target" in output


def test_source_sobolev_checker_rejects_claim_promotion(capsys):
    promoted = replace(_row(), continuum_source_enclosed=True)

    exit_code = main([], rows_evaluator=lambda full: (promoted,))
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "first_failed_gate=claim_boundary" in output


def test_source_sobolev_checker_rejects_unknown_options():
    with pytest.raises(SystemExit):
        main(["--not-a-real-option"])

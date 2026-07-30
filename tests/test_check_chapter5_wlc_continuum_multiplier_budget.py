from scripts.check_chapter5_wlc_continuum_multiplier_budget import (
    Chapter5WLCContinuumMultiplierBudgetRow,
    main,
)


def _row(**overrides):
    keyword = dict(
        available_lambda_slack=9.7e-7,
        current_multiplier_error_upper=2e-3,
        current_high_residual=1.1e-3,
        high_residual_ceiling_lower=4e-7,
        certified_bound_reduction_factor=2750.0,
        low_multiplier_affine_norm=1.9,
        low_multiplier_remainder_frobenius_upper=0.1,
        low_multiplier_lipschitz=2.0,
        high_generator_lipschitz=0.5,
        authoritative_source_evaluated=False,
        source_displacement_inside_certified_ball=True,
        multiplier_budget_audited=True,
        multiplier_precision_sufficient=False,
        density_parameterized_multiplier_transfer=False,
        thermodynamic_tail_transfer=False,
        status="chapter5_wlc_continuum_multiplier_budget_insufficient",
    )
    keyword.update(overrides)
    return Chapter5WLCContinuumMultiplierBudgetRow(**keyword)


def test_smoke_checker_accepts_an_audited_fail_closed_budget(capsys):
    assert main([], evaluator=lambda: _row()) == 0

    output = capsys.readouterr().out
    assert "multiplier_budget_audited=true" in output
    assert "multiplier_precision_sufficient=false" in output
    assert "thermodynamic_tail_transfer=false" in output
    assert "check=passed" in output


def test_checker_rejects_an_unexplained_thermodynamic_promotion(capsys):
    assert main(
        [],
        evaluator=lambda: _row(thermodynamic_tail_transfer=True),
    ) == 1

    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out


def test_checker_rejects_a_nonpositive_residual_ceiling(capsys):
    assert main(
        [],
        evaluator=lambda: _row(high_residual_ceiling_lower=0.0),
    ) == 1

    assert "first_failed_gate=precision_budget" in capsys.readouterr().out


def test_full_checker_requires_authoritative_provenance(capsys):
    assert main(
        ["--mode", "full"],
        evaluator=lambda: _row(),
    ) == 1

    assert "first_failed_gate=provenance" in capsys.readouterr().out

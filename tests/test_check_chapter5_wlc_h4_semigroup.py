from dataclasses import replace

from scripts.check_chapter5_wlc_h4_semigroup import (
    _evaluate_row,
    main,
)


def test_h4_semigroup_checker_accepts_center_tail_with_claim_boundary(capsys):
    row = _evaluate_row(full=False)

    result = main([], evaluator=lambda: row)

    assert result == 0
    output = capsys.readouterr().out
    assert "semigroup_h2_prefactor_upper=" in output
    assert "semigroup_h4_envelope_enclosed=true" in output
    assert "source_center_remote_tail_enclosed=true" in output
    assert "numerical_high_residual_subordinate=true" in output
    assert "represented_interval_enclosed=false" in output
    assert "multiplier_precision_sufficient=false" in output
    assert "source_rectangle_transferred=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_h4_semigroup_checker_rejects_root_promotion(capsys):
    row = replace(
        _evaluate_row(full=False),
        joint_interval_newton=True,
        continuous_coexistence_root_certified=True,
    )

    result = main([], evaluator=lambda: row)

    assert result == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out

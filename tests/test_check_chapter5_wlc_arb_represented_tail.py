from dataclasses import replace

from scripts.check_chapter5_wlc_arb_represented_tail import (
    _evaluate_row,
    main,
)


def test_arb_represented_tail_checker_accepts_finite_claim_only(capsys):
    row = _evaluate_row(full=False)

    result = main([], evaluator=lambda: row)

    assert result == 0
    output = capsys.readouterr().out
    assert "finite_galerkin_residual_enclosed=true" in output
    assert "infinite_galerkin_transfer_enclosed=false" in output
    assert "represented_interval_enclosed=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_arb_represented_tail_checker_rejects_infinite_promotion(capsys):
    row = replace(
        _evaluate_row(full=False),
        infinite_galerkin_transfer_enclosed=True,
        represented_interval_enclosed=True,
    )

    result = main([], evaluator=lambda: row)

    assert result == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out

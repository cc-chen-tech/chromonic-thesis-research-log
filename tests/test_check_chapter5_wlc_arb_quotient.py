import numpy as np
import pytest

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from scripts.check_chapter5_wlc_arb_quotient import (
    Chapter5WLCArbQ0Source,
    main,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is an optional rigorous dependency",
)


def test_arb_q0_checker_reports_binary64_bound_without_continuum_promotion(capsys):
    source = Chapter5WLCArbQ0Source(
        normalized_physical_quotient=np.diag([0.425, 1.1]),
        reported_finite_ratio=0.425,
        source_residual=1e-12,
        root_converged=True,
    )

    exit_code = main([], source_evaluator=lambda: source)
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "binary64_quotient_lower_bound_certified=true" in output
    assert "certified_lower_bound=0.42" in output
    assert "upstream_finite_operator_enclosed=false" in output
    assert "continuum_source_enclosed=false" in output
    assert "continuum_goldstone_quotient_enclosed=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed: Arb binary64 quotient lower bound certified" in output


def test_arb_q0_checker_fails_closed_when_trial_bound_is_too_large(capsys):
    source = Chapter5WLCArbQ0Source(
        normalized_physical_quotient=np.diag([0.40, 1.1]),
        reported_finite_ratio=0.40,
        source_residual=1e-12,
        root_converged=True,
    )

    exit_code = main([], source_evaluator=lambda: source)
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "binary64_quotient_lower_bound_certified=false" in output
    assert "first_failed_gate=arb_shifted_ldlt" in output


def test_arb_q0_checker_rejects_unknown_cli_options():
    with pytest.raises(SystemExit):
        main(["--not-a-real-option"])

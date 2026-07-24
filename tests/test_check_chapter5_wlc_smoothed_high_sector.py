from dataclasses import replace
from pathlib import Path
import os
import subprocess
import sys

from scripts import check_chapter5_wlc_smoothed_high_sector as checker


def test_smoothed_high_sector_bundle_is_fail_closed():
    bundle = checker.evaluate_bundle()

    assert bundle.theorem_closed
    assert not bundle.finite_diagnostic_evaluated
    assert bundle.finite_diagnostic_closed
    assert bundle.conditional_lowest_cutoff == 6
    assert bundle.production_lowest_cutoff is None
    assert not bundle.response_sobolev_certified
    assert not bundle.production_gate_passed
    assert checker.failed_gate(bundle) is None


def test_smoothed_high_sector_checker_rejects_claim_promotion():
    bundle = checker.evaluate_bundle()
    broken = replace(bundle, production_gate_passed=True)

    assert checker.failed_gate(broken) == "claim_boundary"


def test_smoothed_high_sector_checker_prints_open_production_gate(capsys):
    assert checker.main([]) == 0
    output = capsys.readouterr().out

    assert "rate=inverse_fifth" in output
    assert "finite_diagnostic_evaluated=false" in output
    assert "diagnostic_C_WLC=380.798709" in output
    assert "production_high_block_threshold=0.1" in output
    assert "conditional_lowest_cutoff=6" in output
    assert "response_sobolev_certified=false" in output
    assert "production_lowest_cutoff=OPEN" in output
    assert "production_gate_passed=false" in output


def test_smoothed_high_sector_checker_runs_as_script():
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository / "src")

    result = subprocess.run(
        [
            sys.executable,
            str(
                repository
                / "scripts"
                / "check_chapter5_wlc_smoothed_high_sector.py"
            ),
        ],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        "check=passed: WLC-smoothed high-sector theorem closed; "
        "ordered response constant open"
    ) in result.stdout


def test_smoothed_high_sector_full_checker_recomputes_finite_diagnostic(capsys):
    assert checker.main(["--mode", "full"]) == 0
    output = capsys.readouterr().out

    assert "finite_diagnostic_evaluated=true" in output
    assert "diagnostic_C_WLC=380.798708" in output
    assert "response_sobolev_certified=false" in output
    assert "production_gate_passed=false" in output

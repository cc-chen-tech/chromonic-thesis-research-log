from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import check_chapter5_wlc_arb_low_directions_l400 as checker


def test_l400_low_direction_smoke_bundle_is_fail_closed():
    bundle = checker._evaluate_smoke_bundle()

    assert tuple(row.label for row in bundle.rows) == checker.DIRECTION_LABELS
    assert all(row.jet_closed for row in bundle.rows)
    assert all(row.diagonal_target_positive for row in bundle.rows)
    rows = {row.label: row for row in bundle.rows}
    assert rows["P4"].variation_charge == pytest.approx(
        0.0018772585298181491
    )
    assert rows["P6"].variation_charge == pytest.approx(
        0.00021375174502770794
    )
    assert bundle.all_sampled_directions_positive
    assert not bundle.authoritative_source_evaluated
    assert not bundle.full_low_tensor_certified
    assert not bundle.continuum_source_enclosed
    assert not bundle.continuum_coercivity
    assert checker._failed_gate(bundle, expected_full=False) is None


def test_l400_low_direction_checker_rejects_missing_direction():
    bundle = checker._evaluate_smoke_bundle()
    broken = replace(bundle, rows=bundle.rows[:-1])

    assert checker._failed_gate(broken, expected_full=False) == "directions"


def test_l400_low_direction_checker_rejects_promoted_claim():
    bundle = checker._evaluate_smoke_bundle()
    broken = replace(bundle, full_low_tensor_certified=True)

    assert checker._failed_gate(broken, expected_full=False) == "claim_boundary"


def test_l400_low_direction_checker_prints_each_direction(capsys):
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out

    for label in checker.DIRECTION_LABELS:
        assert f"direction={label}" in output
    assert "all_sampled_directions_positive=true" in output
    assert "full_low_tensor_certified=false" in output
    assert "continuum_source_enclosed=false" in output
    assert "continuum_coercivity=false" in output


def test_l400_low_direction_checker_runs_as_a_script():
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository / "src")

    result = subprocess.run(
        [
            sys.executable,
            str(
                repository
                / "scripts"
                / "check_chapter5_wlc_arb_low_directions_l400.py"
            ),
            "--mode",
            "smoke",
        ],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "check=passed: sampled L400 low directions closed" in result.stdout

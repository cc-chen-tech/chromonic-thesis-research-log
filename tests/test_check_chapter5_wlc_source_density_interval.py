from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from scripts import check_chapter5_wlc_source_density_interval as checker


def test_density_interval_is_wide_enough_for_the_joint_root_image():
    assert checker.TARGET_DENSITY_RADIUS >= 3e-6
    assert (
        checker.EVIDENCE_DENSITY_RADIUS
        > checker.TARGET_DENSITY_RADIUS
    )


def test_density_interval_checker_smoke_is_partial_and_fail_closed(capsys):
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "center_low_response_enclosed=true" in output
    assert "correlated_high_comparison_enclosed=true" in output
    assert "combined_low_response_uniform=false" in output
    assert "complete_high_response_uniform=false" in output
    assert "mass_target_density_correction_enclosed=false" in output
    assert "stationary_source_density_derivative_enclosed=false" in output
    assert "density_parameterized_source_tube=false" in output
    assert "check=passed:" in output


def test_density_interval_checker_rejects_final_claim_promotion(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        density_parameterized_source_tube=True,
    )

    assert checker.main(["--mode", "smoke"], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output


def test_density_interval_checker_rejects_integer_evidence_marker(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        center_low_response_enclosed=1,
    )

    assert checker.main(["--mode", "smoke"], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=evidence_types" in output


def test_density_interval_checker_accepts_source_tube_promotion(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        authoritative_source_evaluated=True,
        combined_low_response_uniform=True,
        complete_high_response_uniform=True,
        mass_target_density_correction_enclosed=True,
        stationary_source_density_derivative_enclosed=True,
        density_parameterized_source_tube=True,
        source_tube_certificate=SimpleNamespace(closed=True),
        status="chapter5_wlc_source_density_interval_tube_enclosed",
    )

    assert checker.main(["--mode", "full"], evaluator=lambda: row) == 0
    output = capsys.readouterr().out
    assert "combined_low_response_uniform=true" in output
    assert "complete_high_response_uniform=true" in output
    assert "mass_target_density_correction_enclosed=true" in output
    assert "stationary_source_density_derivative_enclosed=true" in output
    assert "density_parameterized_source_tube=true" in output


def test_density_interval_checker_rejects_low_only_full_promotion(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        authoritative_source_evaluated=True,
        combined_low_response_uniform=True,
        source_tube_certificate=SimpleNamespace(closed=True),
        status="chapter5_wlc_source_density_interval_tube_enclosed",
    )

    assert checker.main(["--mode", "full"], evaluator=lambda: row) == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out


def test_source_energy_norms_use_the_full_source_degree():
    density = 2.5
    basis = even_legendre_wlc_basis(10, 512)
    weights = -2.0 * density * basis.onsager_eigenvalues[1:]
    energy = np.asarray((3.0, 4.0, 0.0, 0.0, 2.0))
    field = np.sqrt(weights) * energy
    generator = np.zeros((6, 6))
    generator[0, 1:] = -field
    comparison = SimpleNamespace(
        source=SimpleNamespace(generator=generator),
        molecular_density=density,
    )

    low, high = checker._source_energy_block_norms(comparison)

    assert low >= 5.0
    assert low < 5.0 + 1e-12
    assert high >= 2.0
    assert high < 2.0 + 1e-12

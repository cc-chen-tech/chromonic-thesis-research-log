from __future__ import annotations

from dataclasses import replace

from scripts.check_chapter5_wlc_continuum_coexistence_bridge import (
    _evaluate_smoke_row,
    main,
)


def test_checker_reports_compatible_interface_and_open_root(capsys):
    assert main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "interface_compatible=true" in output
    assert "density_parameterized_source_tube=false" in output
    assert "thermodynamic_tail_transfer=false" in output
    assert "joint_interval_newton=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed: P20-S24 interface compatible" in output


def test_checker_fails_if_interface_does_not_close(capsys):
    row = replace(_evaluate_smoke_row(), interface_compatible=False)
    assert main(["--mode", "smoke"], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=interface_compatibility" in output
    assert "check=failed" in output


def test_checker_fails_if_point_is_promoted_to_density_tube(capsys):
    row = replace(
        _evaluate_smoke_row(),
        density_parameterized_source_tube=True,
    )
    assert main(["--mode", "smoke"], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output
    assert "check=failed" in output


def test_full_checker_accepts_only_typed_density_tube_stage(capsys):
    row = replace(
        _evaluate_smoke_row(),
        authoritative_source_evaluated=True,
        density_parameterized_source_tube=True,
        status="chapter5_wlc_continuum_coexistence_density_tube_ready",
    )

    assert main(["--mode", "full"], evaluator=lambda: row) == 0
    output = capsys.readouterr().out
    assert "density_parameterized_source_tube=true" in output
    assert "thermodynamic_tail_transfer=false" in output
    assert "continuous_coexistence_root_certified=false" in output

from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_fixed_mass_one_high_transport as checker


def test_smoke_row_closes_only_the_p242_plus_fixed_mass_cross_gate():
    row = checker._evaluate_smoke_row()

    assert row.assessment.closed
    assert row.assessment.fixed_mass_p242_plus_cross_certified
    assert row.fixed_mass_cross_upper < row.maximum_cross_response
    assert row.three_shell_comparison_enclosed
    assert row.p2468_bandwidth_certified
    assert row.p242_plus_selection_zeros_certified
    assert row.conditional_stationary_source_angular_tail_enclosed
    assert not row.assessment.fixed_mass_tensor_certified
    assert not row.assessment.componentwise_correction_localized
    assert not row.assessment.continuum_source
    assert not row.assessment.continuum_coercivity
    assert not row.assessment.full_sphere


def test_checker_rejects_promotion_of_the_continuum_source(capsys):
    row = checker._evaluate_smoke_row()
    promoted = replace(
        row,
        assessment=replace(row.assessment, continuum_source=True),
    )

    exit_code = checker.main([], evaluator=lambda: promoted)

    assert exit_code == 1
    assert "check=failed:claim_boundary" in capsys.readouterr().out


def test_checker_reports_the_fixed_mass_cross_certificate(capsys):
    exit_code = checker.main([], evaluator=checker._evaluate_smoke_row)

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "fixed_mass_p242_plus_cross_certified=1" in output
    assert "fixed_mass_tensor_certified=0" in output
    assert "componentwise_correction_localized=0" in output
    assert "continuum_source=0" in output
    assert "continuum_coercivity=0" in output
    assert "full_sphere=0" in output


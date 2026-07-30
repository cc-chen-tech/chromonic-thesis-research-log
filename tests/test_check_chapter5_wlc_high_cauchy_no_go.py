from __future__ import annotations

from dataclasses import replace

from scripts.check_chapter5_wlc_high_cauchy_no_go import (
    _baseline_result,
    failed_gate,
    main,
)


def test_high_cauchy_no_go_checker_reports_strict_route_exclusion(capsys):
    assert main([]) == 0
    output = capsys.readouterr().out

    assert "transverse_fourth_lower=43171.078869" in output
    assert "fourth_response_budget=42744.492477" in output
    assert "proof_route_excluded=true" in output
    assert "high_sector_certified=false" in output
    assert "continuum_coercivity=false" in output
    assert "check=passed" in output


def test_high_cauchy_no_go_checker_fails_closed_without_strict_excess():
    row = replace(
        _baseline_result(),
        fourth_response_budget=50000.0,
        minimum_budget_excess=-5159.0,
        proof_route_excluded=False,
        status="chapter5_wlc_dimension_free_cauchy_route_not_excluded",
    )

    assert failed_gate(row) == "route_not_excluded"

from __future__ import annotations

from scripts import check_chapter5_wlc_arb_p2_p10_correlated_l400 as checker


def test_smoke_bundle_is_explicitly_fail_closed():
    bundle = checker._evaluate_smoke_bundle()

    assert bundle.maximum_degree == 400
    assert bundle.common_degree == 2
    assert bundle.high_degree == 10
    assert not bundle.authoritative_source_evaluated
    assert not bundle.one_high_response_certified
    assert not bundle.uniform_high_tensor_certified
    assert not bundle.continuum_source_enclosed
    assert not bundle.continuum_coercivity


def test_smoke_main_reports_open_production_gate(capsys):
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "common_mode=P2" in output
    assert "high_mode=P10" in output
    assert "one_high_response_certified=false" in output
    assert "uniform_high_tensor_certified=false" in output


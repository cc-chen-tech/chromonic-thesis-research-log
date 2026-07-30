from dataclasses import replace

from scripts import check_chapter5_wlc_source_density_interval as checker


def test_density_interval_checker_smoke_is_partial_and_fail_closed(capsys):
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "center_low_response_enclosed=true" in output
    assert "correlated_high_comparison_enclosed=true" in output
    assert "combined_low_response_uniform=false" in output
    assert "complete_high_response_uniform=false" in output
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


def test_density_interval_checker_accepts_only_low_product_promotion(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        authoritative_source_evaluated=True,
        combined_low_response_uniform=True,
        status="chapter5_wlc_source_density_interval_low_product_enclosed",
    )

    assert checker.main(["--mode", "full"], evaluator=lambda: row) == 0
    output = capsys.readouterr().out
    assert "combined_low_response_uniform=true" in output
    assert "complete_high_response_uniform=false" in output
    assert "density_parameterized_source_tube=false" in output

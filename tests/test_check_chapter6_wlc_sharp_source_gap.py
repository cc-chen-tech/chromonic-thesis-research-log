from dataclasses import replace

from scripts import check_chapter6_wlc_sharp_source_gap as checker


def test_sharp_source_gap_smoke_closes_quadratic_cross_penalty(capsys):
    row = checker._evaluate_smoke_row()

    assert row.uniform_ball_gap_lower > 1.3
    assert row.gap_improvement_factor > 2.0
    assert row.quadratic_cross_penalty_used
    assert checker._failed_gate(row, expected_full=False) is None
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "uniform_ball_gap_lower=1.36900898089" in output
    assert "continuum_source_enclosed=0" in output
    assert "check=passed: sharp Chapter 6 source gap closed" in output


def test_sharp_source_gap_rejects_continuum_promotion():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(
        replace(row, continuum_source_enclosed=True),
        expected_full=False,
    ) == "claim_boundary"

from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_p16_plus_exterior_envelope as checker


def test_smoke_result_sums_exterior_p16_plus_without_finite_promotion(capsys):
    result = checker._evaluate_smoke_result()

    assert checker._failed_gate(result, expected_full=False) is None
    assert result.minimum_high_degree == 16
    assert result.normalized_high_block_matrix[0][2] > 0.0
    assert result.normalized_marker_enclosed
    assert result.onsager_degree_tail_summed
    assert result.exterior_p16_plus_sector_certified
    assert result.exterior_p16_plus_frobenius_upper < result.mixed_fourth_target
    assert not result.finite_l120_p16_p240_sector_enclosed
    assert not result.complete_p16_plus_sector_enclosed
    assert not result.full_p2468_ball_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "exterior_p16_plus_sector_certified=1" in output
    assert "complete_p16_plus_sector_enclosed=0" in output


def test_checker_rejects_complete_sector_claim_promotion():
    result = replace(
        checker._evaluate_smoke_result(),
        complete_p16_plus_sector_enclosed=True,
    )

    assert checker._failed_gate(
        result,
        expected_full=False,
    ) == "claim_boundary"

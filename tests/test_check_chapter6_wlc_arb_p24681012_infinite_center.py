from dataclasses import replace

from scripts import (
    check_chapter6_wlc_arb_p24681012_infinite_center as checker,
)


def test_smoke_center_tensor_keeps_ball_claims_open() -> None:
    row = checker._evaluate_smoke_row()

    assert row.degrees == (2, 4, 6, 8, 10, 12)
    assert row.direction_count == row.component_count == 126
    assert row.total_frobenius_upper >= row.pure_p2468_frobenius_upper > 0.0
    assert row.total_frobenius_upper >= row.mixed_p1012_frobenius_upper > 0.0
    assert row.mixed_p1012_frobenius_upper >= row.mixed_p10_frobenius_upper > 0.0
    assert row.mixed_p1012_frobenius_upper >= row.mixed_p12_frobenius_upper > 0.0
    assert row.mixed_p1012_frobenius_upper < row.mixed_fourth_tensor_target
    assert row.exact_frame_certified
    assert row.every_directional_jet_enclosed
    assert row.infinite_length_sum_certified
    assert row.length_cutoff_removed
    assert row.p24681012_center_tensor_enclosed
    assert row.mixed_p1012_center_tensor_enclosed
    assert not row.p24681012_ball_tensor_enclosed
    assert not row.finite_low_tensor_certified
    assert row.status == "closed"
    assert checker._failed_gate(row, expected_full=False) is None


def test_checker_rejects_ball_claim_promotion() -> None:
    row = checker._evaluate_smoke_row()

    assert (
        checker._failed_gate(
            replace(row, p24681012_ball_tensor_enclosed=True),
            expected_full=False,
        )
        == "claim_boundary"
    )


def test_checker_main_reports_pass(capsys) -> None:
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "component_count=126" in output
    assert "p24681012_center_tensor_enclosed=1" in output
    assert "p24681012_ball_tensor_enclosed=0" in output
    assert "finite_low_tensor_certified=0" in output
    assert "check=passed" in output

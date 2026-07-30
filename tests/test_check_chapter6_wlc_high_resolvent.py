from dataclasses import replace

from scripts import check_chapter6_wlc_high_resolvent as checker


def test_smoke_row_closes_high_resolvent_without_continuum_claim() -> None:
    row = checker._evaluate_smoke_row()

    assert row.maximum_degree == 60
    assert row.next_even_degree == 62
    assert row.operator_ball_radius == 0.025
    assert row.diffusion_floor == 195.3
    assert row.high_block_margin_lower > 190.0
    assert row.high_row_resolvent_norm_upper < 0.028
    assert row.high_projector_row_norm_upper < 0.0064
    assert row.operator_ball_enclosed
    assert row.high_block_resolvent_closed
    assert row.conditional_only
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert row.status == "closed"
    assert checker._failed_gate(row, expected_full=False) is None


def test_checker_rejects_promoted_claim_boundary() -> None:
    row = checker._evaluate_smoke_row()

    assert (
        checker._failed_gate(
            replace(row, continuum_source_enclosed=True),
            expected_full=False,
        )
        == "claim_boundary"
    )
    assert (
        checker._failed_gate(
            replace(row, continuum_coercivity=True),
            expected_full=False,
        )
        == "claim_boundary"
    )


def test_checker_main_reports_pass(capsys) -> None:
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "high_block_resolvent_closed=1" in output
    assert "continuum_source_enclosed=0" in output
    assert "continuum_coercivity=0" in output
    assert "check=passed" in output

from dataclasses import replace

from scripts import check_chapter6_wlc_arb_p1012_source_fibers as checker


def _closed_row() -> checker.Chapter6WLCArbP1012SourceFibersRow:
    fibers = tuple(
        checker.Chapter6P1012SourceFiberSummary(
            degree=degree,
            fiber_axis=axis,
            cell_count=2,
            spectral_gap_lower=0.18,
            maximum_total_frobenius_upper=12.0,
            maximum_fiber_free_frobenius_upper=10.0,
            maximum_mixed_fiber_frobenius_upper=2.0,
            mixed_target_margin_factor=1350.0,
            source_fiber_enclosed=True,
        )
        for degree, axis in zip(
            checker.CHAPTER6_P1012_SOURCE_FIBER_DEGREES,
            checker.CHAPTER6_P1012_SOURCE_FIBER_AXES,
        )
    )
    return checker.Chapter6WLCArbP1012SourceFibersRow(
        precision_bits=128,
        modal_degrees=(2, 4, 6, 8, 10, 12),
        component_count=126,
        working_energy_radius=0.012,
        root_max_abs_residual=1e-13,
        source_spectral_gap_lower=0.22,
        mixed_fourth_tensor_target=2701.0,
        fibers=fibers,
        elapsed_seconds=1.0,
        authoritative_source_evaluated=True,
        exact_frame_certified=True,
        every_source_directional_jet_enclosed=True,
        p10_source_fiber_enclosed=True,
        p12_source_fiber_enclosed=True,
        p1012_source_fibers_enclosed=True,
        p24681012_ball_tensor_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def test_closed_source_fibers_keep_ball_claim_open() -> None:
    row = _closed_row()

    assert checker._failed_gate(row) is None
    assert row.p1012_source_fibers_enclosed
    assert not row.p24681012_ball_tensor_enclosed
    assert not row.finite_low_tensor_certified


def test_checker_rejects_ball_claim_promotion() -> None:
    row = _closed_row()

    assert (
        checker._failed_gate(
            replace(row, p24681012_ball_tensor_enclosed=True)
        )
        == "claim_boundary"
    )


def test_checker_main_reports_pass(capsys) -> None:
    row = _closed_row()

    assert checker.main(["--mode", "full"], evaluator=lambda: row) == 0
    output = capsys.readouterr().out
    assert "p10_maximum_mixed_frobenius_upper=2" in output
    assert "p12_maximum_mixed_frobenius_upper=2" in output
    assert "mixed_fourth_tensor_target=2701" in output
    assert "p10_mixed_target_margin_factor=1350" in output
    assert "p1012_source_fibers_enclosed=1" in output
    assert "p24681012_ball_tensor_enclosed=0" in output
    assert "finite_low_tensor_certified=0" in output
    assert "check=passed" in output

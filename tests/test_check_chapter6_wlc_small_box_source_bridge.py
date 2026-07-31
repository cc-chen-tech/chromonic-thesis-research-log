from __future__ import annotations

from dataclasses import replace

from scripts import check_chapter6_wlc_small_box_source_bridge as checker


def _authoritative_row():
    return checker._build_row(
        maximum_degree=200,
        working_energy_radius=0.0045,
        low_coordinate_radius=0.0045 / 16.0,
        small_box_spectral_gap_lower=0.18361917384494925,
        small_box_low_response_upper=0.7126633794403429,
        high_response_upper=0.00437167343111419,
        high_residual_upper=0.0039611299337343588,
        exterior_cross_upper=0.00708784626637902,
        center_jacobian_steps=(3e-6, 1e-6, 3e-7),
        center_p10_p200_cross_diagnostics=(
            0.01789877295305308,
            0.01789877289836934,
            0.017898773195105994,
        ),
        small_box_response_certified=True,
        exterior_cross_certified=True,
        authoritative_source_evaluated=True,
    )


def test_authoritative_row_closes_only_the_small_box_bridge() -> None:
    row = _authoritative_row()

    assert checker._failed_gate(row, expected_full=True) is None
    assert row.bridge.closed
    assert row.small_box_response_certified
    assert row.exterior_cross_certified
    assert row.bridge.finite_band_target_derived
    assert row.bridge.center_p10_p200_diagnostic_below_target
    assert not row.bridge.finite_band_cross_certified
    assert not row.bridge.localized_transport_certified
    assert not row.bridge.continuum_source
    assert not row.bridge.continuum_coercivity
    assert not row.bridge.full_sphere


def test_smoke_row_validates_structure_without_authoritative_claims() -> None:
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert not row.authoritative_source_evaluated
    assert not row.small_box_response_certified
    assert not row.exterior_cross_certified
    assert not row.bridge.closed
    assert not row.bridge.finite_band_target_derived


def test_slice_neighborhood_uses_energy_to_field_embedding() -> None:
    assert checker._slice_neighborhood_field_error(
        2.0292267479275656,
        0.0045,
    ) == 0.01826304073134809


def test_checker_rejects_a_failed_authoritative_small_box(capsys) -> None:
    row = _authoritative_row()
    failed = replace(
        row,
        small_box_response_certified=False,
        bridge=replace(
            row.bridge,
            small_box_response_certified=False,
            finite_band_target_derived=False,
            status="chapter6_wlc_small_box_source_bridge_open",
        ),
    )

    exit_code = checker.main(
        ["--mode", "full"],
        evaluator=lambda: failed,
    )

    assert exit_code == 1
    assert "check=failed:small_box" in capsys.readouterr().out


def test_checker_rejects_continuum_source_promotion(capsys) -> None:
    row = _authoritative_row()
    promoted = replace(
        row,
        bridge=replace(row.bridge, continuum_source=True),
    )

    exit_code = checker.main(
        ["--mode", "full"],
        evaluator=lambda: promoted,
    )

    assert exit_code == 1
    assert "check=failed:claim_boundary" in capsys.readouterr().out


def test_checker_reports_the_remaining_finite_band_gate(capsys) -> None:
    exit_code = checker.main(
        ["--mode", "full"],
        evaluator=_authoritative_row,
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "small_box_response_certified=1" in output
    assert "finite_band_cross_target=0.0190044994426627" in output
    assert "center_p10_p200_cross_diagnostic=0.017898773195106" in output
    assert "finite_band_cross_certified=0" in output
    assert "continuum_source=0" in output
    assert "continuum_coercivity=0" in output
    assert "full_sphere=0" in output

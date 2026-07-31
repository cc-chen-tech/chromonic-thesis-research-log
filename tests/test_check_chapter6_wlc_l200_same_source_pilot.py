from dataclasses import replace

from scripts import check_chapter6_wlc_l200_same_source_pilot as checker


def _row(**updates):
    row = checker.Chapter6L200SameSourcePilotRow(
        source_state_fingerprint="1" * 64,
        operator_fingerprint="2" * 64,
        orthant_id="0000",
        coordinate_bounds=((-0.00028125, 0.0),) * 4,
        support_degrees=(10,),
        spectral_gap_lower=0.18,
        low_cross_component_uppers=(0.01, 0.005, 0.002, 0.001),
        group_cross_upper=0.0115,
        root_residual_upper=1e-12,
        source_state_recorded=True,
        operator_recorded=True,
        same_source_low_context=True,
        same_operator_response=True,
        base_cell_enclosed=True,
        every_low_cross_response_enclosed=True,
        single_cell_pilot_enclosed=True,
        finite_l200_response_certified=False,
        nonzero_high_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        authoritative_source_evaluated=True,
        status="chapter6_l200_same_source_single_cell_pilot_enclosed",
    )
    return replace(row, **updates)


def test_pilot_row_closes_only_one_same_source_cell() -> None:
    row = _row()

    assert checker._failed_gate(row, expected_authoritative=True) is None
    assert row.single_cell_pilot_enclosed
    assert not row.finite_l200_response_certified
    assert not row.nonzero_high_base
    assert not row.continuum_source
    assert not row.continuum_coercivity
    assert not row.full_sphere


def test_pilot_fails_closed_on_operator_drift() -> None:
    row = _row(
        same_operator_response=False,
        single_cell_pilot_enclosed=False,
        status="chapter6_l200_same_source_single_cell_pilot_open",
    )

    assert checker._failed_gate(row, expected_authoritative=True) == "operator"


def test_pilot_cli_reports_the_single_cell_boundary(capsys) -> None:
    code = checker.main(["--mode", "full"], evaluator=lambda: _row())

    assert code == 0
    output = capsys.readouterr().out
    assert "orthant_id=0000" in output
    assert "support_degrees=(10,)" in output
    assert "same_operator_response=1" in output
    assert "single_cell_pilot_enclosed=1" in output
    assert "finite_l200_response_certified=0" in output
    assert "check=passed: one same-source L200 pilot cell enclosed" in output

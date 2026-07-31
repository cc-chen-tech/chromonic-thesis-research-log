from __future__ import annotations

from dataclasses import replace

import pytest

from scripts import (
    check_chapter6_wlc_componentwise_schur_localization as checker,
)


def test_smoke_records_the_conditional_principal_channel_boundary(
    capsys,
) -> None:
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: row,
    ) == 0
    output = capsys.readouterr().out
    assert "l100_negative_control_confirmed=1" in output
    assert "principal_exterior_cross_target_met=1" in output
    assert "fixed_mass_tensor_certified=0" in output
    assert "componentwise_correction_localized=0" in output
    assert row.l100_principal_cross_bound > row.maximum_cross_response
    assert row.l120_principal_cross_bound < row.maximum_cross_response
    assert row.l100_negative_control_confirmed
    assert row.principal_exterior_cross_target_met
    assert not row.authoritative_source_evaluated
    assert not row.fixed_mass_tensor_certified
    assert not row.componentwise_correction_localized


def test_checker_rejects_a_missing_negative_control() -> None:
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(
        replace(
            row,
            l100_principal_cross_bound=0.02,
            l100_negative_control_confirmed=False,
        ),
        expected_full=False,
    ) == "negative_control"


def test_checker_rejects_an_exterior_bound_above_the_sharp_target() -> None:
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(
        replace(
            row,
            l120_principal_cross_bound=0.022,
            l120_cross_margin=-0.001,
            principal_exterior_cross_target_met=False,
        ),
        expected_full=False,
    ) == "principal_target"


@pytest.mark.parametrize(
    "field",
    (
        "fixed_mass_tensor_certified",
        "componentwise_correction_localized",
        "localized_transport_certified",
        "finite_angular_transport_certified",
        "uniform_l200_low_block",
        "nonzero_p10_base",
        "nonzero_p12_plus_base",
        "continuum_source",
        "continuum_coercivity",
        "full_sphere",
    ),
)
def test_checker_rejects_broad_claim_promotion(field: str) -> None:
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(
        replace(row, **{field: True}),
        expected_full=False,
    ) == "claim_boundary"


def test_checker_rejects_smoke_as_authoritative() -> None:
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(
        replace(row, authoritative_source_evaluated=True),
        expected_full=False,
    ) == "provenance"

from __future__ import annotations

from dataclasses import replace

import pytest

from scripts import check_chapter6_wlc_p2468_slice_response as checker


def test_smoke_slice_response_certifies_taylor_and_conditional_budget(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_maximum_degree == 200
    assert row.source_residual_maximum_degree == 200
    assert row.low_tensor_maximum_degree == 60
    assert row.quadratic_direction_count == 10
    assert row.direction_count == 20
    assert row.center_cubic_frobenius_upper == pytest.approx(
        0.39734668339356155
    )
    assert row.uniform_fourth_frobenius_upper == pytest.approx(
        3129.08846556161
    )
    assert row.exact_quadratic_frame_certified
    assert row.every_quadratic_directional_jet_enclosed
    assert row.source_quadratic_tensor_enclosed
    assert row.center_low_response_bound == pytest.approx(
        0.317428815924247
    )
    assert row.finite_angular_truncation_only
    assert not row.finite_angular_transport_certified
    assert row.uniform_p2468_low_response_bound == pytest.approx(
        0.350898896713331
    )
    assert row.schur_energy_correction_bound < row.working_energy_radius
    assert row.correction_radius_margin > 0.0
    assert row.finite_angular_taylor_certified
    assert row.conditional_schur_budget_verified
    assert row.conditional_correction_subordinate
    assert row.outward_scalar_arithmetic_certified
    assert row.status == "conditional_budget_only"
    assert not row.nonzero_high_base_transport
    assert not row.continuum_source
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "finite_angular_taylor_certified=1" in output
    assert "status=conditional_budget_only" in output
    assert "nonzero_high_base_transport=0" in output
    assert "continuum_source=0" in output


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("nonzero_high_base_transport", True),
        ("finite_angular_transport_certified", True),
        ("nonzero_p10_base", True),
        ("nonzero_p12_plus_base", True),
        ("continuum_source", True),
        ("continuum_coercivity", True),
        ("full_sphere", True),
    ),
)
def test_slice_response_checker_rejects_claim_promotion(field, value):
    row = replace(checker._evaluate_smoke_row(), **{field: value})

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


def test_slice_response_checker_rejects_tampered_schur_output():
    row = replace(
        checker._evaluate_smoke_row(),
        schur_energy_correction_bound=1e-9,
    )

    assert checker._failed_gate(row, expected_full=False) == "theorem_identity"


def test_slice_response_checker_requires_outward_scalar_arithmetic():
    row = replace(
        checker._evaluate_smoke_row(),
        outward_scalar_arithmetic_certified=False,
    )

    assert checker._failed_gate(row, expected_full=False) == "components"

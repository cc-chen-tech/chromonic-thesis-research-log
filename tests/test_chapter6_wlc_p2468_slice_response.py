from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from chromonic.chapter6_wlc_p2468_slice_response import (
    evaluate_chapter6_wlc_p2468_slice_response_bound,
)


def _authoritative_bound():
    return evaluate_chapter6_wlc_p2468_slice_response_bound(
        center_low_response_bound=0.317428815924247,
        center_cubic_frobenius_upper=0.39734668339356155,
        uniform_fourth_frobenius_upper=3129.08846556161,
        working_energy_radius=0.0045,
        certified_p2468_energy_radius=0.012319963762320953,
        high_response_bound=0.00437167343111,
        high_residual_bound=0.0039611299337343588,
    )


def test_p2468_slice_taylor_and_conditional_schur_budget_are_verified():
    result = _authoritative_bound()

    assert result.third_variation_charge == pytest.approx(
        0.0017880600752710268
    )
    assert result.fourth_variation_charge == pytest.approx(
        0.0316820207138113
    )
    assert result.uniform_p2468_low_response_bound == pytest.approx(
        0.350898896713331
    )
    assert result.schur_energy_correction_bound == pytest.approx(
        0.003995242176721
    )
    assert result.correction_radius_margin == pytest.approx(
        0.000504757823278998
    )
    assert result.finite_angular_taylor_certified
    assert result.conditional_schur_budget_verified
    assert result.conditional_correction_subordinate
    assert result.outward_scalar_arithmetic_certified
    assert result.conditional_budget_verified
    assert result.status == "conditional_budget_only"
    assert Fraction.from_float(result.cross_response_bound) ** 2 >= (
        Fraction.from_float(result.uniform_p2468_low_response_bound)
        * Fraction.from_float(result.high_response_bound)
    )


def test_p2468_slice_bound_keeps_broad_claims_false():
    result = _authoritative_bound()

    assert not result.slice_invariance_certified
    assert not result.uniform_l200_low_block
    assert not result.nonzero_high_base_transport
    assert not result.nonzero_p10_base
    assert not result.nonzero_p12_plus_base
    assert not result.continuum_source
    assert not result.continuum_coercivity
    assert not result.full_sphere
    assert not replace(
        result,
        continuum_source=True,
    ).conditional_budget_verified


def test_p2468_slice_bound_rejects_radius_outside_certified_ball():
    with pytest.raises(ValueError, match="certified P2468 energy radius"):
        evaluate_chapter6_wlc_p2468_slice_response_bound(
            center_low_response_bound=0.2,
            center_cubic_frobenius_upper=0.4,
            uniform_fourth_frobenius_upper=3.0,
            working_energy_radius=0.02,
            certified_p2468_energy_radius=0.01,
            high_response_bound=0.01,
            high_residual_bound=0.001,
        )

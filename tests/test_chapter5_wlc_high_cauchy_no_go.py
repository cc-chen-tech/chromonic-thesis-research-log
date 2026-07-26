from __future__ import annotations

import pytest

from chromonic.chapter5_wlc_high_cauchy_no_go import (
    evaluate_chapter5_wlc_dimension_free_cauchy_no_go,
)


def _baseline():
    return evaluate_chapter5_wlc_dimension_free_cauchy_no_go(
        activity_prefactor=1.0,
        molecular_density=2.365513476625477,
        reduced_multiplier_lower=0.3700150329317,
        high_interaction_embedding=0.707159195857702,
        full_interaction_embedding=1.927625579144212,
        maximum_admissible_angular_gap=1.1583667178734804,
        fourth_response_budget=42744.4924770385,
    )


def test_baseline_dimension_free_cauchy_route_is_analytically_excluded():
    result = _baseline()

    assert result.closed
    assert result.cauchy_factor_lower == pytest.approx(512.0)
    assert result.transverse_fourth_lower == pytest.approx(
        43171.07886984406
    )
    assert result.transverse_fourth_lower > result.fourth_response_budget
    assert result.minimum_budget_excess == pytest.approx(
        426.58639280556235
    )
    assert result.proof_route_excluded


def test_no_go_does_not_promote_a_physical_continuum_claim():
    result = _baseline()

    assert not result.high_sector_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity
    assert result.status == "chapter5_wlc_dimension_free_cauchy_route_excluded"


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("activity_prefactor", 0.0),
        ("molecular_density", -1.0),
        ("reduced_multiplier_lower", 0.0),
        ("high_interaction_embedding", -0.1),
        ("full_interaction_embedding", 0.0),
        ("maximum_admissible_angular_gap", 0.0),
        ("fourth_response_budget", -1.0),
    ),
)
def test_no_go_rejects_nonpositive_inputs(name, value):
    keyword = dict(
        activity_prefactor=1.0,
        molecular_density=2.0,
        reduced_multiplier_lower=0.3,
        high_interaction_embedding=0.7,
        full_interaction_embedding=1.9,
        maximum_admissible_angular_gap=1.1,
        fourth_response_budget=42.0,
    )
    keyword[name] = value

    with pytest.raises(ValueError):
        evaluate_chapter5_wlc_dimension_free_cauchy_no_go(**keyword)

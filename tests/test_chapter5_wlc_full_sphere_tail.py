from __future__ import annotations

from dataclasses import replace
import math

import pytest

from chromonic.chapter5_wlc_full_sphere_tail import (
    certify_chapter5_wlc_full_sphere_high_tail,
)


def _certificate(**overrides):
    arguments = {
        "molecular_density": 2.36551231444,
        "minimum_high_degree": 14,
        "retained_separation_lower_bound": 0.377207476411,
        "normalized_grand_response_upper": 0.5,
        "continuum_source_enclosed": True,
        "response_majorant_enclosed": True,
        "full_sphere_insertion_enclosed": True,
        "full_sphere_generator_comparison_enclosed": True,
        "fixed_mass_positivity_enclosed": True,
    }
    arguments.update(overrides)
    return certify_chapter5_wlc_full_sphere_high_tail(**arguments)


def test_positive_tail_margin_closes_only_nonrotational_high_tail():
    result = _certificate()

    assert result.closed
    assert result.arb_onsager_recurrence_enclosed
    assert result.onsager_weighted_tail_upper > 0.07422664
    assert result.continuum_high_tail_enclosed
    assert result.high_response_trace_upper < (
        result.retained_separation_lower_bound
    )
    assert result.nonrotational_continuum_separation_lower_bound > 0.0
    assert not result.continuum_goldstone_quotient
    assert not result.continuum_coercivity


def test_trace_and_lower_bound_are_outward():
    result = _certificate()
    exact_float_product = (
        result.normalized_grand_response_upper
        * 2.0
        * result.molecular_density
        * result.onsager_weighted_tail_upper
    )

    assert result.high_response_trace_upper >= exact_float_product
    assert result.nonrotational_continuum_separation_lower_bound <= (
        result.retained_separation_lower_bound
        - result.high_response_trace_upper
    )


def test_nonpositive_margin_fails_closed():
    result = _certificate(normalized_grand_response_upper=2.0)

    assert not result.closed
    assert not result.continuum_high_tail_enclosed
    assert result.nonrotational_continuum_separation_lower_bound < 0.0


@pytest.mark.parametrize(
    "flag",
    (
        "continuum_source_enclosed",
        "response_majorant_enclosed",
        "full_sphere_insertion_enclosed",
        "full_sphere_generator_comparison_enclosed",
        "fixed_mass_positivity_enclosed",
    ),
)
def test_missing_proof_premise_fails_closed(flag):
    result = _certificate(**{flag: False})
    assert not result.closed
    assert not result.continuum_high_tail_enclosed


def test_claim_promotion_cannot_be_forged_by_replacement():
    result = _certificate()
    assert not replace(result, continuum_goldstone_quotient=True).closed
    assert not replace(result, continuum_coercivity=True).closed


@pytest.mark.parametrize(
    ("keyword", "value"),
    (
        ("molecular_density", math.nan),
        ("minimum_high_degree", 13),
        ("retained_separation_lower_bound", 0.0),
        ("normalized_grand_response_upper", -0.1),
    ),
)
def test_invalid_inputs_raise(keyword, value):
    with pytest.raises((TypeError, ValueError)):
        _certificate(**{keyword: value})

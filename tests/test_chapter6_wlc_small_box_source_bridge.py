from __future__ import annotations

from dataclasses import replace

import pytest

from chromonic.chapter6_wlc_small_box_source_bridge import (
    evaluate_chapter6_wlc_small_box_source_bridge,
)


LOW_RESPONSE = 0.7126633794403429
HIGH_RESPONSE = 0.00437167343111419
HIGH_RESIDUAL = 0.0039611299337343588
LOW_COORDINATE_RADIUS = 0.0045 / 16.0
EXTERIOR_CROSS = 0.00708784626637902
CENTER_FINITE_BAND_DIAGNOSTIC = 0.017898773195105994


def _bridge():
    return evaluate_chapter6_wlc_small_box_source_bridge(
        low_response_bound=LOW_RESPONSE,
        high_response_bound=HIGH_RESPONSE,
        high_residual_bound=HIGH_RESIDUAL,
        low_coordinate_radius=LOW_COORDINATE_RADIUS,
        low_dimension=4,
        exterior_cross_upper=EXTERIOR_CROSS,
        center_p10_p200_cross_diagnostic=(
            CENTER_FINITE_BAND_DIAGNOSTIC
        ),
        small_box_response_certified=True,
        exterior_cross_certified=True,
        authoritative_source_evaluated=True,
    )


def test_small_box_bridge_derives_the_finite_band_cross_target() -> None:
    result = _bridge()

    assert result.closed
    assert result.total_cross_ceiling == pytest.approx(
        0.02028320891185588,
        rel=2e-15,
    )
    assert result.finite_band_cross_target == pytest.approx(
        0.019004499442662692,
        rel=2e-15,
    )
    assert result.center_p10_p200_cross_diagnostic == pytest.approx(
        CENTER_FINITE_BAND_DIAGNOSTIC,
    )
    assert result.center_p10_p200_diagnostic_margin == pytest.approx(
        0.0011057262475566987,
        rel=2e-15,
    )
    assert result.small_box_response_certified
    assert result.exterior_cross_certified
    assert result.finite_band_target_derived
    assert result.center_p10_p200_diagnostic_below_target


def test_small_box_bridge_rejects_an_exterior_bound_that_exhausts_target() -> None:
    with pytest.raises(ValueError, match="exhausts"):
        evaluate_chapter6_wlc_small_box_source_bridge(
            low_response_bound=LOW_RESPONSE,
            high_response_bound=HIGH_RESPONSE,
            high_residual_bound=HIGH_RESIDUAL,
            low_coordinate_radius=LOW_COORDINATE_RADIUS,
            low_dimension=4,
            exterior_cross_upper=0.021,
            center_p10_p200_cross_diagnostic=0.0,
            small_box_response_certified=True,
            exterior_cross_certified=True,
            authoritative_source_evaluated=True,
        )


def test_center_cross_is_diagnostic_only() -> None:
    result = _bridge()

    assert result.center_p10_p200_diagnostic_below_target
    assert not result.finite_band_cross_certified
    assert not result.localized_transport_certified
    assert not result.continuum_source


@pytest.mark.parametrize(
    "field",
    (
        "finite_band_cross_certified",
        "localized_transport_certified",
        "nonzero_p10_base",
        "nonzero_p12_plus_base",
        "continuum_source",
        "continuum_coercivity",
        "full_sphere",
    ),
)
def test_small_box_bridge_rejects_broad_claim_promotion(field: str) -> None:
    assert not replace(_bridge(), **{field: True}).closed


@pytest.mark.parametrize(
    ("updates", "error"),
    (
        ({"low_response_bound": 1.0}, ValueError),
        ({"high_response_bound": -0.1}, ValueError),
        ({"high_residual_bound": 0.0}, ValueError),
        ({"low_coordinate_radius": True}, TypeError),
        ({"low_dimension": 0}, ValueError),
        ({"exterior_cross_upper": float("nan")}, ValueError),
        ({"small_box_response_certified": 1}, TypeError),
        ({"exterior_cross_certified": 1}, TypeError),
        ({"authoritative_source_evaluated": 1}, TypeError),
    ),
)
def test_small_box_bridge_rejects_invalid_inputs(updates, error) -> None:
    arguments = {
        "low_response_bound": LOW_RESPONSE,
        "high_response_bound": HIGH_RESPONSE,
        "high_residual_bound": HIGH_RESIDUAL,
        "low_coordinate_radius": LOW_COORDINATE_RADIUS,
        "low_dimension": 4,
        "exterior_cross_upper": EXTERIOR_CROSS,
        "center_p10_p200_cross_diagnostic": (
            CENTER_FINITE_BAND_DIAGNOSTIC
        ),
        "small_box_response_certified": True,
        "exterior_cross_certified": True,
        "authoritative_source_evaluated": True,
    }
    arguments.update(updates)

    with pytest.raises(error):
        evaluate_chapter6_wlc_small_box_source_bridge(**arguments)

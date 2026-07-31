from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_componentwise_schur import (
    chapter6_adversarial_psd_schur_block,
    evaluate_chapter6_componentwise_schur_target,
)
from chromonic.chapter6_wlc_schur_slaving import (
    evaluate_chapter6_wlc_schur_slaving_bound,
)


LOW_RESPONSE = 0.700919034715969
HIGH_RESPONSE = 0.00437167343111419
HIGH_RESIDUAL = 0.0039611299337343588
PERMITTED_LOW_CORRECTION = 0.0045 / 16.0


def _target():
    return evaluate_chapter6_componentwise_schur_target(
        low_response_bound=LOW_RESPONSE,
        high_response_bound=HIGH_RESPONSE,
        high_residual_bound=HIGH_RESIDUAL,
        permitted_low_correction=PERMITTED_LOW_CORRECTION,
        low_dimension=4,
        asymmetric_coordinate_box=True,
    )


def test_cross_ceiling_is_the_exact_low_correction_boundary() -> None:
    result = _target()
    boundary = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=result.low_response_bound,
        high_response_bound=result.high_response_bound,
        cross_response_bound=result.maximum_magnitude_cross_response,
        low_residual_bound=0.0,
        high_residual_bound=result.high_residual_bound,
    )

    assert result.generic_psd_cross_response == pytest.approx(
        0.05535511829478831,
    )
    assert result.maximum_magnitude_cross_response == pytest.approx(
        0.021111007951207902,
        rel=2e-15,
    )
    assert boundary.low_correction_bound <= result.permitted_low_correction
    assert boundary.low_correction_bound == pytest.approx(
        result.permitted_low_correction,
        rel=3e-14,
    )
    assert result.generic_psd_cross_response > (
        result.maximum_magnitude_cross_response
    )
    assert result.sharp_cross_target_derived
    assert result.closed


@pytest.mark.parametrize(
    "unit_direction",
    (
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.full(4, 0.5),
    ),
)
def test_scalar_psd_data_allow_every_low_direction(
    unit_direction: np.ndarray,
) -> None:
    result = _target()
    response, residual = chapter6_adversarial_psd_schur_block(
        low_response_bound=result.low_response_bound,
        high_response_bound=result.high_response_bound,
        cross_response_bound=result.maximum_magnitude_cross_response,
        high_residual_bound=result.high_residual_bound,
        low_direction=unit_direction,
    )
    correction = np.linalg.solve(np.eye(5) - response, residual)
    low = correction[:4]

    assert np.linalg.eigvalsh(response)[0] >= -2e-15
    assert np.linalg.norm(low) == pytest.approx(
        result.permitted_low_correction,
        rel=3e-14,
    )
    assert low / np.linalg.norm(low) == pytest.approx(unit_direction)
    assert result.scalar_psd_information_insufficient
    assert not result.asymmetric_box_certified_from_scalar_data


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("componentwise_correction_localized", True),
        ("localized_transport_certified", True),
        ("finite_angular_transport_certified", True),
        ("uniform_l200_low_block", True),
        ("nonzero_p10_base", True),
        ("nonzero_p12_plus_base", True),
        ("continuum_source", True),
        ("continuum_coercivity", True),
        ("full_sphere", True),
    ],
)
def test_scalar_target_rejects_broad_claim_promotion(
    field: str,
    value: bool,
) -> None:
    assert not replace(_target(), **{field: value}).closed


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"low_response_bound": True}, TypeError),
        ({"low_response_bound": 1.0}, ValueError),
        ({"high_response_bound": -0.1}, ValueError),
        ({"high_residual_bound": float("nan")}, ValueError),
        ({"permitted_low_correction": 0.0}, ValueError),
        ({"low_dimension": 0}, ValueError),
        ({"low_dimension": 2.5}, TypeError),
        ({"asymmetric_coordinate_box": 1}, TypeError),
    ],
)
def test_scalar_target_rejects_invalid_inputs(arguments, error) -> None:
    values = {
        "low_response_bound": LOW_RESPONSE,
        "high_response_bound": HIGH_RESPONSE,
        "high_residual_bound": HIGH_RESIDUAL,
        "permitted_low_correction": PERMITTED_LOW_CORRECTION,
        "low_dimension": 4,
        "asymmetric_coordinate_box": True,
    }
    values.update(arguments)

    with pytest.raises(error):
        evaluate_chapter6_componentwise_schur_target(**values)


def test_adversarial_block_rejects_nonunit_or_incompatible_data() -> None:
    with pytest.raises(ValueError):
        chapter6_adversarial_psd_schur_block(
            low_response_bound=LOW_RESPONSE,
            high_response_bound=HIGH_RESPONSE,
            cross_response_bound=math.sqrt(
                LOW_RESPONSE * HIGH_RESPONSE
            )
            * 1.01,
            high_residual_bound=HIGH_RESIDUAL,
            low_direction=(1.0, 0.0, 0.0, 0.0),
        )
    with pytest.raises(ValueError):
        chapter6_adversarial_psd_schur_block(
            low_response_bound=LOW_RESPONSE,
            high_response_bound=HIGH_RESPONSE,
            cross_response_bound=0.01,
            high_residual_bound=HIGH_RESIDUAL,
            low_direction=(2.0, 0.0, 0.0, 0.0),
        )

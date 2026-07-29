import math

import pytest

from chromonic.chapter5_wlc_correlated_source_response import (
    certify_chapter5_wlc_correlated_source_tensor_block,
)


def test_correlated_source_tensor_block_closes_with_two_ball_bound():
    result = certify_chapter5_wlc_correlated_source_tensor_block(
        signed_order=0,
        center_separation_lower_bound=0.4,
        low_source_tensor_norm_upper=18.914,
        high_source_tensor_norm_upper=0.113,
        low_energy_radius=0.001195,
        high_energy_radius=0.001695,
        every_mixed_tensor_enclosed=True,
    )

    assert result.closed
    assert result.response_variation_upper_bound < 0.023
    assert result.transferred_separation_lower_bound > 0.377
    assert result.every_mixed_tensor_enclosed
    assert result.correlated_source_tensor_response_transferred
    assert not result.continuum_high_tail_enclosed
    assert not result.continuum_coercivity


def test_correlated_source_tensor_block_fails_if_charge_uses_margin():
    result = certify_chapter5_wlc_correlated_source_tensor_block(
        signed_order=2,
        center_separation_lower_bound=0.05,
        low_source_tensor_norm_upper=60.0,
        high_source_tensor_norm_upper=1.0,
        low_energy_radius=0.001,
        high_energy_radius=0.001,
        every_mixed_tensor_enclosed=True,
    )

    assert not result.closed
    assert result.response_variation_upper_bound >= 0.05
    assert result.transferred_separation_lower_bound <= 0.0
    assert not result.correlated_source_tensor_response_transferred


@pytest.mark.parametrize(
    ("name", "value", "error"),
    (
        ("signed_order", 0.5, TypeError),
        ("center_separation_lower_bound", math.nan, ValueError),
        ("low_source_tensor_norm_upper", -0.1, ValueError),
        ("high_energy_radius", 0.0, ValueError),
        ("every_mixed_tensor_enclosed", 1, TypeError),
    ),
)
def test_correlated_source_response_block_rejects_invalid_controls(
    name,
    value,
    error,
):
    arguments = {
        "signed_order": 0,
        "center_separation_lower_bound": 0.4,
        "low_source_tensor_norm_upper": 1.0,
        "high_source_tensor_norm_upper": 0.1,
        "low_energy_radius": 0.001,
        "high_energy_radius": 0.001,
        "every_mixed_tensor_enclosed": True,
    }
    arguments[name] = value

    with pytest.raises(error):
        certify_chapter5_wlc_correlated_source_tensor_block(**arguments)

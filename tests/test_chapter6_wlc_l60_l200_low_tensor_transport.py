from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter6_wlc_l60_l200_low_tensor_transport import (
    evaluate_chapter6_wlc_l60_l200_source_identity,
)


def _identity(**overrides):
    values = {
        "low_maximum_degree": 60,
        "high_maximum_degree": 200,
        "low_molecular_density": 2.745984325468291,
        "high_molecular_density": 2.745984325468291,
        "low_lambda_effective": 1.8949782222625713,
        "high_lambda_effective": 1.8949782222625713,
        "low_field_coefficients": np.linspace(-0.4, 0.2, 30),
        "high_field_coefficients": np.concatenate(
            (np.linspace(-0.4, 0.2, 30), np.zeros(70))
        ),
    }
    values.update(overrides)
    return evaluate_chapter6_wlc_l60_l200_source_identity(**values)


def test_l60_l200_source_identity_closes_only_for_the_same_p60_source():
    result = _identity()

    assert result.closed
    assert result.low_maximum_degree == 60
    assert result.high_maximum_degree == 200
    assert result.density_absolute_difference == 0.0
    assert result.lambda_absolute_difference == 0.0
    assert result.low_field_max_absolute_difference == 0.0
    assert result.high_field_tail_l2_norm == 0.0
    assert result.same_projected_source
    assert result.zero_high_field_tail
    assert result.angular_galerkin_transport_only
    assert not result.nonzero_high_base_transport
    assert not result.continuum_source
    assert not result.continuum_coercivity
    assert not result.full_sphere
    assert not result.low_field_coefficients.flags.writeable
    assert not result.high_field_coefficients.flags.writeable


@pytest.mark.parametrize(
    ("name", "overrides"),
    (
        (
            "density",
            {"high_molecular_density": 2.745984325468292},
        ),
        (
            "lambda",
            {"high_lambda_effective": 1.894978222262572},
        ),
        (
            "low_field",
            {
                "high_field_coefficients": np.concatenate(
                    (np.linspace(-0.4, 0.2, 30) + 1e-15, np.zeros(70))
                )
            },
        ),
        (
            "high_tail",
            {
                "high_field_coefficients": np.concatenate(
                    (np.linspace(-0.4, 0.2, 30), np.array([1e-30]), np.zeros(69))
                )
            },
        ),
    ),
)
def test_l60_l200_source_identity_fails_closed_on_any_source_change(
    name,
    overrides,
):
    result = _identity(**overrides)

    assert not result.closed, name
    assert result.status == "chapter6_wlc_l60_l200_source_identity_open"
    assert not result.angular_galerkin_transport_only


def test_l60_l200_source_identity_rejects_wrong_dimensions_and_nonfinite_data():
    with pytest.raises(ValueError, match="low_field_coefficients"):
        _identity(low_field_coefficients=np.zeros(29))
    with pytest.raises(ValueError, match="high_field_coefficients"):
        _identity(high_field_coefficients=np.zeros(99))
    with pytest.raises(ValueError, match="finite"):
        _identity(high_molecular_density=np.inf)
    with pytest.raises(ValueError, match="even integer"):
        _identity(high_maximum_degree=199)


def test_l60_l200_source_identity_claim_promotions_do_not_close():
    result = _identity()

    assert not replace(result, continuum_source=True).closed
    assert not replace(result, continuum_coercivity=True).closed
    assert not replace(result, full_sphere=True).closed
    assert not replace(result, nonzero_high_base_transport=True).closed

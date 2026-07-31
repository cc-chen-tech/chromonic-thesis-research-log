from __future__ import annotations

import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_correlated_response import (
    chapter6_one_high_envelope_first_response,
    chapter6_one_high_envelope_third_response,
    evaluate_chapter6_one_high_all_length_response,
)


def _symmetric_expm(generator):
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    return (eigenvectors * np.exp(eigenvalues)) @ eigenvectors.T


def _symmetric_expm_frechet(generator, direction):
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    transformed = eigenvectors.T @ direction @ eigenvectors
    divided = np.empty_like(transformed)
    for row, left in enumerate(eigenvalues):
        for column, right in enumerate(eigenvalues):
            if row == column:
                divided[row, column] = math.exp(left)
            else:
                divided[row, column] = (
                    math.exp(left) - math.exp(right)
                ) / (left - right)
    return eigenvectors @ (divided * transformed) @ eigenvectors.T


def _aggregate(generator, activity):
    transfer = _symmetric_expm(generator)
    resolvent = np.linalg.inv(np.eye(len(generator)) - transfer)
    axis = np.zeros(len(generator))
    axis[0] = 1.0
    return float(activity * axis @ transfer @ resolvent @ axis)


def test_all_length_one_high_identity_matches_finite_difference():
    generator = np.array([[-0.7, 0.1], [0.1, -1.4]])
    high_direction = np.array([[0.2, -0.05], [-0.05, -0.1]])
    activity = 0.8
    density = 2.3
    transfer = _symmetric_expm(generator)
    transfer_high = _symmetric_expm_frechet(generator, high_direction)

    result = evaluate_chapter6_one_high_all_length_response(
        one_step_transfer=transfer,
        one_step_high_derivative=transfer_high,
        activity_prefactor=activity,
        molecular_density=density,
    )

    step = 1e-5
    finite_difference = (
        _aggregate(generator + step * high_direction, activity)
        - _aggregate(generator - step * high_direction, activity)
    ) / (2.0 * step * density)
    assert result.closed
    assert result.normalized_one_high_response == pytest.approx(
        finite_difference,
        rel=1e-9,
        abs=1e-11,
    )
    assert result.transfer_spectral_radius_upper < 1.0
    assert not result.fixed_mass_tensor_certified


def test_envelope_third_response_matches_polynomial_composition():
    partials = {
        "h_fff": 1.1,
        "h_ff_lambda": -0.4,
        "h_f_lambda2": 0.7,
        "h_lambda3": -0.2,
        "h_f_lambda": 0.3,
        "h_lambda2": -0.6,
        "h_lambda": 0.9,
    }
    lambda_derivatives = (0.2, -0.3, 0.5)
    result = chapter6_one_high_envelope_third_response(
        **partials,
        multiplier_f=lambda_derivatives[0],
        multiplier_ff=lambda_derivatives[1],
        multiplier_fff=lambda_derivatives[2],
    )

    expected = (
        partials["h_fff"]
        + 3.0 * partials["h_ff_lambda"] * lambda_derivatives[0]
        + 3.0
        * partials["h_f_lambda2"]
        * lambda_derivatives[0] ** 2
        + partials["h_lambda3"] * lambda_derivatives[0] ** 3
        + 3.0 * partials["h_f_lambda"] * lambda_derivatives[1]
        + 3.0
        * partials["h_lambda2"]
        * lambda_derivatives[0]
        * lambda_derivatives[1]
        + partials["h_lambda"] * lambda_derivatives[2]
    )
    assert result.closed
    assert result.response == pytest.approx(expected)
    assert math.isclose(sum(result.signed_contributions), expected)
    assert result.high_multiplier_derivatives_required == 0
    assert not result.fixed_mass_tensor_certified


def test_envelope_first_response_uses_only_the_low_multiplier_derivative():
    result = chapter6_one_high_envelope_first_response(
        h_v=0.7,
        h_lambda=-0.4,
        multiplier_v=0.3,
    )

    assert result.closed
    assert result.signed_contributions == pytest.approx((0.7, -0.12))
    assert result.response == pytest.approx(0.58)
    assert result.high_multiplier_derivatives_required == 0
    assert not result.fixed_mass_tensor_certified
    assert not result.continuum_source_enclosed


def test_all_length_one_high_identity_rejects_noncontractive_transfer():
    with pytest.raises(ValueError, match="spectral radius"):
        evaluate_chapter6_one_high_all_length_response(
            one_step_transfer=np.diag([1.0, 0.5]),
            one_step_high_derivative=np.eye(2),
            activity_prefactor=0.8,
            molecular_density=2.3,
        )

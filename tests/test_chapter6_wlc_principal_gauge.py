from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from chromonic.chapter6_wlc_principal_gauge import (
    evaluate_chapter6_wlc_principal_eigenjet,
    evaluate_chapter6_wlc_principal_gauge,
)


def test_principal_gauge_is_exact_under_scalar_normalization():
    generator = np.array([[2.0, 0.3], [0.3, -1.0]])
    result = evaluate_chapter6_wlc_principal_gauge(
        generator,
        lambda_effective=2.7,
        interaction_embedding=0.4,
        energy_radius=0.1,
    )

    assert result.closed
    assert result.principal_gauge_identity_closed
    assert result.gauge_identity_error <= 32 * np.finfo(float).eps * 3.0
    assert result.reduced_lambda == pytest.approx(
        2.7 - result.principal_eigenvalue
    )
    assert result.uniform_angular_gap_lower == pytest.approx(
        result.angular_spectral_gap - 0.08
    )
    assert not result.fixed_mass_tensor_certified
    assert not result.continuum_source_enclosed


def test_uniform_principal_derivative_bounds_have_kato_scaling():
    result = evaluate_chapter6_wlc_principal_gauge(
        np.diag([0.0, 2.0]),
        lambda_effective=3.0,
        interaction_embedding=0.5,
        energy_radius=0.1,
    )
    gap = 2.0 - 0.1

    assert result.uniform_angular_gap_lower == pytest.approx(gap)
    assert result.reduced_resolvent_norm_upper == pytest.approx(1.0 / gap)
    assert result.principal_derivative_upper_bounds == pytest.approx(
        (
            0.5,
            2 * 0.5**2 / gap,
            12 * 0.5**3 / gap**2,
            120 * 0.5**4 / gap**3,
        )
    )


def test_principal_eigenjet_matches_exact_two_by_two_second_order():
    gap = 3.0
    off_diagonal = 0.4
    generator = np.diag([0.0, gap])
    direction = np.array([[0.2, off_diagonal], [off_diagonal, -0.1]])
    result = evaluate_chapter6_wlc_principal_eigenjet(generator, direction)

    assert result.closed
    assert result.eigenvalue_derivatives[0] == pytest.approx(-0.1)
    assert result.eigenvalue_derivatives[1] == pytest.approx(
        2.0 * off_diagonal**2 / gap
    )
    assert result.maximum_coefficient_residual < 1e-12
    assert result.transverse_gauge_error < 1e-12
    assert result.projector_identity_residual < 1e-12
    assert result.projector_eigen_residual < 1e-12
    assert all(
        abs(value) <= bound
        for value, bound in zip(
            result.eigenvalue_derivatives,
            result.derivative_upper_bounds,
        )
    )
    assert all(
        value <= bound
        for value, bound in zip(
            result.projector_derivative_norms,
            result.projector_derivative_upper_bounds,
        )
    )


def test_projector_bounds_follow_transverse_resolvent_recursion():
    result = evaluate_chapter6_wlc_principal_gauge(
        np.diag([0.0, 2.0]),
        lambda_effective=3.0,
        interaction_embedding=0.5,
        energy_radius=0.1,
    )
    ratio = 0.5 / 1.9

    assert result.principal_projector_derivative_upper_bounds == pytest.approx(
        (2 * ratio, 12 * ratio**2, 120 * ratio**3, 1680 * ratio**4)
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"generator": np.eye(2)}, "simple principal"),
        (
            {
                "generator": np.diag([0.0, 1.0]),
                "interaction_embedding": 10.0,
                "energy_radius": 0.1,
            },
            "exhausts",
        ),
    ],
)
def test_principal_gauge_rejects_missing_gap(kwargs, message):
    arguments = {
        "generator": np.diag([0.0, 2.0]),
        "lambda_effective": 3.0,
        "interaction_embedding": 0.5,
        "energy_radius": 0.1,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        evaluate_chapter6_wlc_principal_gauge(**arguments)


def test_closed_rejects_promoted_tensor_claim():
    result = evaluate_chapter6_wlc_principal_gauge(
        np.diag([0.0, 2.0]),
        lambda_effective=3.0,
        interaction_embedding=0.5,
        energy_radius=0.1,
    )

    assert not replace(result, fixed_mass_tensor_certified=True).closed

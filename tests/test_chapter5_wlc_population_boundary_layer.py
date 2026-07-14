from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from chromonic.chapter5_wlc_population_boundary_layer import (
    chapter5_wlc_population_boundary_profile,
    derive_chapter5_wlc_population_boundary_law,
    evaluate_chapter5_wlc_population_boundary_universal,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
    solve_chapter5_wlc_rigid_binodal_asymptote,
)


def _laguerre_profile(x, terms=4000):
    x = float(x)
    previous = 1.0
    current = 1.0 - x
    partial = -current
    previous_partial = 0.0
    for degree in range(2, terms + 1):
        following = (
            (2.0 * degree - 1.0 - x) * current
            - (degree - 1.0) * previous
        ) / degree
        previous_partial = partial
        partial += (-1.0) ** degree * following / degree
        previous, current = current, following
    cesaro_endpoint = 0.5 * (partial + previous_partial)
    return 4.0 * np.exp(-x) * cesaro_endpoint


def _split_profile_integrals(points=400):
    nodes, weights = np.polynomial.legendre.leggauss(points)
    totals = np.zeros(3)
    for lower, upper in ((0.0, 8.0), (8.0, 32.0), (32.0, 80.0)):
        x = lower + 0.5 * (nodes + 1.0) * (upper - lower)
        w = 0.5 * (upper - lower) * weights
        profile = chapter5_wlc_population_boundary_profile(x)
        totals += (
            np.sum(w * profile),
            np.sum(w * x * profile),
            np.sum(w * profile**2),
        )
    return totals


def test_population_boundary_profile_is_vectorized_readonly_and_finite():
    x = np.array([0.0, 0.1, 1.0, 4.0, 12.0, 100.0])
    profile = chapter5_wlc_population_boundary_profile(x)

    assert profile.shape == x.shape
    assert profile[0] == pytest.approx(-4.0 * np.log(2.0), rel=2e-15)
    assert np.all(np.isfinite(profile))
    assert not profile.flags.writeable
    with pytest.raises(ValueError):
        profile[0] = 0.0


@pytest.mark.parametrize("value", [-1.0, np.inf, -np.inf, np.nan, True])
def test_population_boundary_profile_rejects_invalid_inputs(value):
    with pytest.raises((TypeError, ValueError), match="nonnegative|finite"):
        chapter5_wlc_population_boundary_profile(value)


@pytest.mark.parametrize("x", [0.0, 0.1, 1.0, 4.0, 12.0])
def test_closed_profile_matches_independent_laguerre_sum(x):
    actual = float(chapter5_wlc_population_boundary_profile(x))
    expected = _laguerre_profile(x)

    assert actual == pytest.approx(expected, abs=2.0e-6)


def test_universal_quadrature_closes_moments_and_l2_amplitude():
    result = evaluate_chapter5_wlc_population_boundary_universal()
    independent = _split_profile_integrals()

    assert result.quadrature_points == 800
    assert result.quadrature_upper == 80.0
    assert result.mass_moment == pytest.approx(0.0, abs=result.identity_budget)
    assert result.second_moment == pytest.approx(2.0, abs=result.identity_budget)
    assert result.relative_l2_amplitude == pytest.approx(
        1.055958637204,
        abs=2.0e-11,
    )
    assert result.profile_l2_integral == pytest.approx(
        2.0 * result.relative_l2_amplitude**2,
        rel=2e-15,
    )
    assert independent[0] / 2.0 == pytest.approx(
        result.mass_moment,
        abs=4.0 * result.identity_budget,
    )
    assert independent[1] / 2.0 == pytest.approx(
        result.second_moment,
        abs=4.0 * result.identity_budget,
    )
    assert np.sqrt(independent[2] / 2.0) == pytest.approx(
        result.relative_l2_amplitude,
        abs=4.0 * result.amplitude_budget,
    )
    assert result.status == "closed"
    with pytest.raises(FrozenInstanceError):
        result.mass_moment = 1.0


@pytest.mark.parametrize("points", [True, 31, 4097, 200.5])
def test_universal_quadrature_rejects_invalid_point_controls(points):
    with pytest.raises((TypeError, ValueError), match="quadrature_points"):
        evaluate_chapter5_wlc_population_boundary_universal(
            quadrature_points=points,
        )


@pytest.mark.parametrize("upper", [0.0, -1.0, np.inf, np.nan, True])
def test_universal_quadrature_rejects_invalid_upper_limit(upper):
    with pytest.raises((TypeError, ValueError), match="quadrature_upper"):
        evaluate_chapter5_wlc_population_boundary_universal(
            quadrature_upper=upper,
        )


def test_conditional_boundary_law_has_no_fit_powers_and_amplitudes():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    universal = evaluate_chapter5_wlc_population_boundary_universal()
    result = derive_chapter5_wlc_population_boundary_law(asymptote)
    expected_epsilon = (
        asymptote.tail_gap_amplitude
        / (2.0 * asymptote.localization_amplitude)
    )

    assert result.epsilon_amplitude == pytest.approx(expected_epsilon, rel=2e-15)
    assert result.relative_l2_amplitude == pytest.approx(
        universal.relative_l2_amplitude * expected_epsilon,
        rel=2e-15,
    )
    assert result.absolute_l2_amplitude == pytest.approx(
        result.relative_l2_amplitude
        * np.sqrt(asymptote.localization_amplitude),
        rel=2e-15,
    )
    assert result.absolute_l2_power == pytest.approx(0.1)
    assert result.relative_l2_power == pytest.approx(-0.3)
    assert result.fixed_mode_power == pytest.approx(-1.1)
    assert result.sobolev_power(0.0) == pytest.approx(0.1)
    assert result.sobolev_power(0.25) == pytest.approx(0.0)
    assert result.sobolev_power(0.5) == pytest.approx(-0.1)
    assert result.sobolev_power(1.0) == pytest.approx(-0.3)
    assert result.fixed_mode_amplitude(2) == pytest.approx(
        -3.0 * np.sqrt(5.0) * expected_epsilon
        / asymptote.localization_amplitude,
        rel=2e-15,
    )
    assert result.claim_label == "conditional_harmonic_population_boundary_law"
    assert result.status == "closed"


@pytest.mark.parametrize("degree", [-2, 0, 1, 3, 2.0, True])
def test_conditional_boundary_law_rejects_invalid_fixed_degree(degree):
    result = derive_chapter5_wlc_population_boundary_law(
        solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    )
    with pytest.raises((TypeError, ValueError), match="positive even"):
        result.fixed_mode_amplitude(degree)


@pytest.mark.parametrize("order", [-0.1, np.inf, np.nan, True])
def test_conditional_boundary_law_rejects_invalid_sobolev_order(order):
    result = derive_chapter5_wlc_population_boundary_law(
        solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    )
    with pytest.raises((TypeError, ValueError), match="Sobolev order"):
        result.sobolev_power(order)


def test_conditional_boundary_law_rejects_malformed_asymptote():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    malformed = Chapter5WLCRigidBinodalAsymptote(
        **{
            **asymptote.__dict__,
            "tail_gap_amplitude": np.nan,
        }
    )

    with pytest.raises(ValueError, match="asymptote.*finite"):
        derive_chapter5_wlc_population_boundary_law(malformed)

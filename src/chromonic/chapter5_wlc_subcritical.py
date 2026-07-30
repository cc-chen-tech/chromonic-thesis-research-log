"""Exact cubic amplitude law for the annealed Chapter 5 WLC spinodal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_bifurcation import (
    Chapter5WLCBifurcationState,
    Chapter5WLCSpinodal,
    solve_chapter5_wlc_infinite_spinodal,
)
from chromonic.odf import onsager_legendre_eigenvalue


P2_GAUNT_CUBIC = 2.0 * np.sqrt(5.0) / 7.0


@dataclass(frozen=True)
class Chapter5WLCFiniteSubcriticalState:
    """Finite-cutoff coefficient of the quadratic P2 residual term."""

    bifurcation: Chapter5WLCBifurcationState
    p2_gaunt_cubic: float
    third_time_integrals: np.ndarray
    cubic_partition_density: float
    cubic_residual_coefficient: float


@dataclass(frozen=True)
class Chapter5WLCSubcriticalState:
    """Infinite-support spinodal and leading nonzero branch slopes."""

    spinodal: Chapter5WLCSpinodal
    p2_gaunt_cubic: float
    cubic_partition_density: float
    cubic_residual_coefficient: float
    gain_density_derivative: float
    field_density_slope: float
    order_density_slope: float


def wlc_third_order_time_integral(
    lengths: np.ndarray,
    angular_degree: int,
    persistence_length: float,
) -> np.ndarray:
    """Return the ordered three-field WLC return integral ``J_l``."""

    contours = np.asarray(lengths, dtype=float)
    if contours.ndim != 1 or len(contours) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(contours)) or np.any(contours <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if (
        not isinstance(angular_degree, (int, np.integer))
        or angular_degree <= 0
        or angular_degree % 2
    ):
        raise ValueError("angular_degree must be a positive even integer")
    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    rate = angular_degree * (angular_degree + 1.0) / (2.0 * persistence)
    scaled = rate * contours
    ratio = np.empty_like(scaled)
    small = scaled < 1e-3
    x = scaled[small]
    ratio[small] = (
        1.0 / 6.0
        - x / 12.0
        + x**2 / 40.0
        - x**3 / 180.0
        + x**4 / 1008.0
    )
    x = scaled[~small]
    ratio[~small] = (
        x - 2.0 + (x + 2.0) * np.exp(-x)
    ) / x**3
    return contours**3 * ratio


def evaluate_chapter5_wlc_finite_subcritical(
    bifurcation: Chapter5WLCBifurcationState,
) -> Chapter5WLCFiniteSubcriticalState:
    """Evaluate the exact finite-cutoff quadratic P2 residual coefficient."""

    if bifurcation.angular_degrees[0] != 2:
        raise ValueError("the bifurcation state must contain P2 as its first mode")
    integrals = wlc_third_order_time_integral(
        lengths=bifurcation.lengths,
        angular_degree=2,
        persistence_length=bifurcation.persistence_length,
    )
    cubic_density = float(
        np.dot(bifurcation.aggregate_densities, integrals)
    )
    kappa2 = float(onsager_legendre_eigenvalue(2))
    coefficient = float(
        -6.0
        * bifurcation.excluded_volume_scale
        * kappa2
        * P2_GAUNT_CUBIC
        * cubic_density
    )
    return Chapter5WLCFiniteSubcriticalState(
        bifurcation=bifurcation,
        p2_gaunt_cubic=float(P2_GAUNT_CUBIC),
        third_time_integrals=integrals,
        cubic_partition_density=cubic_density,
        cubic_residual_coefficient=coefficient,
    )


def evaluate_chapter5_wlc_subcritical_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5WLCSubcriticalState:
    """Return the exact infinite-geometric P2 branch direction at spinodal."""

    spinodal = solve_chapter5_wlc_infinite_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
    )
    q = float(np.exp(-float(beta) * float(stacking_energy)))
    r = spinodal.geometric_ratio
    a = 3.0 / float(persistence_length)
    s = float(np.exp(-a))

    def g0(value: float) -> float:
        return value / (1.0 - value)

    def g1(value: float) -> float:
        return value / (1.0 - value) ** 2

    cubic_density = float(
        q
        / a**3
        * (
            a * g1(r)
            - 2.0 * g0(r)
            + a * g1(r * s)
            + 2.0 * g0(r * s)
        )
    )
    kappa2 = float(onsager_legendre_eigenvalue(2))
    excluded = float(excluded_volume_scale)
    coefficient = float(
        -6.0 * excluded * kappa2 * P2_GAUNT_CUBIC * cubic_density
    )

    g1_prime = (1.0 + r) / (1.0 - r) ** 3
    g0_prime = 1.0 / (1.0 - r) ** 2
    susceptibility_density_derivative_r = (
        2.0 * q * g1_prime / a
        - 2.0
        * q
        / a**2
        * (g0_prime - s / (1.0 - r * s) ** 2)
    )
    molecular_density_derivative_r = q * g1_prime
    gain_derivative = float(
        -2.0
        * excluded
        * kappa2
        * susceptibility_density_derivative_r
        / molecular_density_derivative_r
    )
    field_slope = gain_derivative / coefficient
    order_slope = (
        -spinodal.effective_susceptibility
        * field_slope
        / np.sqrt(5.0)
    )
    return Chapter5WLCSubcriticalState(
        spinodal=spinodal,
        p2_gaunt_cubic=float(P2_GAUNT_CUBIC),
        cubic_partition_density=cubic_density,
        cubic_residual_coefficient=coefficient,
        gain_density_derivative=gain_derivative,
        field_density_slope=float(field_slope),
        order_density_slope=float(order_slope),
    )

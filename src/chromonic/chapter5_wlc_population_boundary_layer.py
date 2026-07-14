"""Universal annealed-population boundary layer for the Chapter 5 WLC."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
)

__all__ = [
    "Chapter5WLCPopulationBoundaryLaw",
    "Chapter5WLCPopulationBoundaryUniversal",
    "chapter5_wlc_population_boundary_profile",
    "derive_chapter5_wlc_population_boundary_law",
    "evaluate_chapter5_wlc_population_boundary_universal",
]

_EULER_GAMMA = 0.5772156649015328606
_REFERENCE_RELATIVE_L2_AMPLITUDE = 1.055958637204
_PROFILE_SERIES_SWITCH = 80.0


@dataclass(frozen=True)
class Chapter5WLCPopulationBoundaryUniversal:
    """Universal moments and norm of the harmonic population profile."""

    quadrature_points: int
    quadrature_upper: float
    profile_l2_integral: float
    relative_l2_amplitude: float
    mass_moment: float
    second_moment: float
    identity_budget: float
    amplitude_budget: float
    status: str


@dataclass(frozen=True)
class Chapter5WLCPopulationBoundaryLaw:
    """Conditional rigid-binodal powers and no-fit profile amplitudes."""

    tail_gap_amplitude: float
    localization_amplitude: float
    top_two_even_spacing_amplitude: float
    epsilon_amplitude: float
    universal_relative_l2_amplitude: float
    absolute_l2_amplitude: float
    relative_l2_amplitude: float
    absolute_l2_power: float
    relative_l2_power: float
    fixed_mode_power: float
    sobolev_threshold: float
    claim_label: str
    status: str

    def fixed_mode_amplitude(self, degree: int) -> float:
        if isinstance(degree, (bool, np.bool_)) or not isinstance(degree, Integral):
            raise TypeError("degree must be a positive even integer")
        normalized = int(degree)
        if normalized <= 0 or normalized % 2:
            raise ValueError("degree must be a positive even integer")
        return float(
            -np.sqrt(2.0 * normalized + 1.0)
            * normalized
            * (normalized + 1.0)
            * self.epsilon_amplitude
            / (2.0 * self.localization_amplitude)
        )

    def sobolev_power(self, order: float) -> float:
        if isinstance(order, (bool, np.bool_)) or not isinstance(
            order,
            (Real, np.integer, np.floating),
        ):
            raise TypeError("Sobolev order must be a finite nonnegative real")
        normalized = float(order)
        if not np.isfinite(normalized) or normalized < 0.0:
            raise ValueError("Sobolev order must be finite and nonnegative")
        return float(0.1 - 0.4 * normalized)


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _nonnegative_finite_array(value: object) -> np.ndarray:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("x must contain finite nonnegative real values")
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError("x must contain finite nonnegative real values") from error
    if np.any(~np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError("x must contain finite nonnegative real values")
    return result


def _profile_power_series(x: np.ndarray) -> np.ndarray:
    z = 0.5 * x
    series = np.full_like(z, -np.log(2.0))
    term = z.copy()
    series += term
    converged = term == 0.0
    eps = np.finfo(float).eps
    for degree in range(1, 512):
        term *= z * degree / (degree + 1.0) ** 2
        series += term
        scaled_term = 4.0 * np.exp(-x) * np.abs(term)
        scaled_sum = 4.0 * np.exp(-x) * np.abs(series)
        converged |= scaled_term <= 8.0 * eps * np.maximum(1.0, scaled_sum)
        if np.all(converged):
            break
    if not np.all(converged):
        raise ValueError("the population boundary profile series did not converge")
    return 4.0 * np.exp(-x) * series


def _profile_scaled_asymptotic(x: float) -> float:
    z = 0.5 * x
    term = 1.0
    series = 1.0
    previous = np.inf
    for degree in range(1, 512):
        term *= degree / z
        if term >= previous:
            break
        series += term
        if term <= 8.0 * np.finfo(float).eps * abs(series):
            break
        previous = term
    scaled_ei = np.exp(-z) * series / z
    logarithmic = np.exp(-x) * (_EULER_GAMMA + np.log(x))
    result = float(4.0 * (scaled_ei - logarithmic))
    if not np.isfinite(result):
        raise ValueError("the scaled population boundary profile is unresolved")
    return result


def chapter5_wlc_population_boundary_profile(x: object) -> np.ndarray:
    """Return ``4 exp(-x) [Ei(x/2)-gamma-log(x)]`` without SciPy."""

    values = _nonnegative_finite_array(x)
    flat = values.reshape(-1)
    result = np.empty_like(flat)
    series_mask = flat <= _PROFILE_SERIES_SWITCH
    if np.any(series_mask):
        result[series_mask] = _profile_power_series(flat[series_mask])
    for index in np.flatnonzero(~series_mask):
        result[index] = _profile_scaled_asymptotic(float(flat[index]))
    return _readonly(result.reshape(values.shape))


def _quadrature_points(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("quadrature_points must be an integer in [32, 4096]")
    result = int(value)
    if not 32 <= result <= 4096:
        raise ValueError("quadrature_points must be in [32, 4096]")
    return result


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


@lru_cache(maxsize=16)
def evaluate_chapter5_wlc_population_boundary_universal(
    quadrature_points: int = 800,
    quadrature_upper: float = 80.0,
) -> Chapter5WLCPopulationBoundaryUniversal:
    """Evaluate universal profile moments by deterministic Gauss quadrature."""

    points = _quadrature_points(quadrature_points)
    upper = _positive_finite(quadrature_upper, "quadrature_upper")
    nodes, weights = np.polynomial.legendre.leggauss(points)
    x = 0.5 * upper * (nodes + 1.0)
    weights = 0.5 * upper * weights
    profile = chapter5_wlc_population_boundary_profile(x)
    mass = float(0.5 * np.dot(weights, profile))
    second = float(0.5 * np.dot(weights, x * profile))
    l2_integral = float(np.dot(weights, profile**2))
    amplitude = float(np.sqrt(0.5 * l2_integral))
    scale = max(1.0, abs(mass), abs(second), abs(l2_integral), abs(amplitude))
    identity_budget = float(
        max(
            2.0e-10,
            512.0 * np.finfo(float).eps * points * scale,
        )
    )
    amplitude_budget = float(
        max(
            5.0e-11,
            512.0 * np.finfo(float).eps * points * scale,
        )
    )
    if not all(np.isfinite(value) for value in (mass, second, l2_integral, amplitude)):
        raise ValueError("the universal profile quadrature must be finite")
    if abs(mass) > identity_budget:
        raise ValueError("the universal population profile violates P0 closure")
    if abs(second - 2.0) > identity_budget:
        raise ValueError("the universal population profile violates its second moment")
    if abs(amplitude - _REFERENCE_RELATIVE_L2_AMPLITUDE) > amplitude_budget:
        raise ValueError("the universal population L2 amplitude is unresolved")
    return Chapter5WLCPopulationBoundaryUniversal(
        quadrature_points=points,
        quadrature_upper=upper,
        profile_l2_integral=l2_integral,
        relative_l2_amplitude=amplitude,
        mass_moment=mass,
        second_moment=second,
        identity_budget=identity_budget,
        amplitude_budget=amplitude_budget,
        status="closed",
    )


def derive_chapter5_wlc_population_boundary_law(
    asymptote: Chapter5WLCRigidBinodalAsymptote,
) -> Chapter5WLCPopulationBoundaryLaw:
    """Compose the universal profile with the no-fit rigid-binodal powers."""

    if not isinstance(asymptote, Chapter5WLCRigidBinodalAsymptote):
        raise TypeError("asymptote must be a Chapter5WLCRigidBinodalAsymptote")
    tail = float(asymptote.tail_gap_amplitude)
    localization = float(asymptote.localization_amplitude)
    values = np.array([tail, localization], dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("asymptote amplitudes must be finite and positive")
    universal = evaluate_chapter5_wlc_population_boundary_universal()
    spacing = float(2.0 * localization)
    epsilon_amplitude = float(tail / spacing)
    relative_amplitude = float(
        universal.relative_l2_amplitude * epsilon_amplitude
    )
    absolute_amplitude = float(relative_amplitude * np.sqrt(localization))
    return Chapter5WLCPopulationBoundaryLaw(
        tail_gap_amplitude=tail,
        localization_amplitude=localization,
        top_two_even_spacing_amplitude=spacing,
        epsilon_amplitude=epsilon_amplitude,
        universal_relative_l2_amplitude=universal.relative_l2_amplitude,
        absolute_l2_amplitude=absolute_amplitude,
        relative_l2_amplitude=relative_amplitude,
        absolute_l2_power=0.1,
        relative_l2_power=-0.3,
        fixed_mode_power=-1.1,
        sobolev_threshold=0.25,
        claim_label="conditional_harmonic_population_boundary_law",
        status="closed",
    )

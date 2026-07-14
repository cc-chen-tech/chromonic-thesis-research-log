"""Universal annealed-population boundary layer for the Chapter 5 WLC."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
)
from chromonic.chapter5_wlc_dominant_shape import (
    Chapter5WLCDominantShapeBound,
)
from chromonic.chapter5_wlc_population_remainder import (
    Chapter5WLCPopulationRemainder,
    chapter5_wlc_population_kernel_r01,
)

__all__ = [
    "Chapter5WLCPopulationBoundaryLaw",
    "Chapter5WLCPopulationBoundaryEndpoint",
    "Chapter5WLCPopulationBoundaryUniversal",
    "chapter5_wlc_population_boundary_profile",
    "derive_chapter5_wlc_population_boundary_law",
    "evaluate_chapter5_wlc_population_boundary_endpoint",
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
        if normalized < 3.0:
            return float(0.1 - 0.4 * normalized)
        return self.fixed_mode_power

    def sobolev_log_correction(self, order: float) -> float:
        self.sobolev_power(order)
        return 0.5 if float(order) == 3.0 else 0.0


@dataclass(frozen=True)
class Chapter5WLCPopulationBoundaryEndpoint:
    """Exact endpoint norms and no-fit harmonic-profile comparisons."""

    source_state_count: int
    source_mode_count: int
    source_maximum_degree: int
    degrees: np.ndarray
    fixed_degrees: np.ndarray
    localization_parameter: float
    tail_gap: float
    top_two_even_spacing: float
    epsilon: float
    r01: float
    absolute_l2: float
    dominant_l2: float
    population_l2: float
    relative_dominant_l2: float
    relative_population_l2: float
    cross_relative_l2: float
    diagonal_relative_l2: float
    excited_cross_relative_l2: float
    hminus_half_norm: float
    hminus_one_norm: float
    fixed_remainder_coefficients: np.ndarray
    fixed_cross_coefficients: np.ndarray
    predicted_cross_relative_l2: float
    cross_profile_ratio: float
    predicted_cross_p2: float
    fixed_p2_profile_ratio: float
    norm_budget: float
    ratio_budget: float
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _readonly_int(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=int, copy=True)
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
        term_index = degree + 1
        past_peak = term_index >= np.ceil(z)
        converged |= past_peak & (
            np.abs(term) <= 8.0 * eps * np.maximum(1.0, np.abs(series))
        )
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


def evaluate_chapter5_wlc_population_boundary_endpoint(
    remainder: Chapter5WLCPopulationRemainder,
    dominant_shape: Chapter5WLCDominantShapeBound,
    universal: Chapter5WLCPopulationBoundaryUniversal,
) -> Chapter5WLCPopulationBoundaryEndpoint:
    """Measure the strong/relative/weak population split at one WLC endpoint."""

    if not isinstance(remainder, Chapter5WLCPopulationRemainder):
        raise TypeError("remainder must be a Chapter5WLCPopulationRemainder")
    if not isinstance(dominant_shape, Chapter5WLCDominantShapeBound):
        raise TypeError("dominant_shape must be a Chapter5WLCDominantShapeBound")
    if not isinstance(universal, Chapter5WLCPopulationBoundaryUniversal):
        raise TypeError("universal must be a Chapter5WLCPopulationBoundaryUniversal")
    if remainder.status != "closed":
        raise ValueError("the population remainder source must be closed")
    if dominant_shape.status != "closed":
        raise ValueError("the dominant shape source must be closed")
    if universal.status != "closed":
        raise ValueError("the universal population profile must be closed")

    state_count = int(remainder.source_state_count)
    mode_count = int(remainder.source_mode_count)
    expected_degree = 2 * (mode_count - 1)
    if (
        state_count != mode_count
        or dominant_shape.source_state_count != state_count
        or dominant_shape.source_maximum_degree != expected_degree
    ):
        raise ValueError("the population and shape source dimensions do not match")
    if mode_count < 4:
        raise ValueError("the endpoint must retain P2, P4, and P6")

    coefficient_arrays = (
        np.asarray(remainder.remainder_coefficients, dtype=float),
        np.asarray(remainder.dominant_coefficients, dtype=float),
        np.asarray(remainder.population_coefficients, dtype=float),
        np.asarray(remainder.dominant_excited_cross, dtype=float),
        np.asarray(remainder.excited_diagonal, dtype=float),
        np.asarray(remainder.excited_excited_cross, dtype=float),
    )
    if any(values.shape != (mode_count,) for values in coefficient_arrays):
        raise ValueError("the endpoint coefficient dimensions do not match")
    if any(np.any(~np.isfinite(values)) for values in coefficient_arrays):
        raise ValueError("the endpoint coefficients must be finite")
    (
        remainder_coefficients,
        dominant_coefficients,
        population_coefficients,
        cross_coefficients,
        diagonal_coefficients,
        excited_cross_coefficients,
    ) = coefficient_arrays

    tail_gap = float(remainder.tail_gap)
    spacing = float(remainder.top_two_even_spacing)
    alpha = float(dominant_shape.trial.localization_parameter)
    if not np.isfinite(tail_gap) or tail_gap <= 0.0:
        raise ValueError("the endpoint tail gap must be finite and positive")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("the endpoint top-two spacing must be finite and positive")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("the endpoint localization parameter must be positive")

    degrees = np.arange(0, 2 * mode_count, 2, dtype=int)
    degree_values = degrees.astype(float)
    absolute = float(np.linalg.norm(remainder_coefficients))
    dominant_norm = float(np.linalg.norm(dominant_coefficients))
    population_norm = float(np.linalg.norm(population_coefficients))
    cross_norm = float(np.linalg.norm(cross_coefficients))
    diagonal_norm = float(np.linalg.norm(diagonal_coefficients))
    excited_cross_norm = float(np.linalg.norm(excited_cross_coefficients))
    hminus_half = float(
        np.sqrt(
            np.sum(
                remainder_coefficients**2
                / np.sqrt(1.0 + degree_values * (degree_values + 1.0))
            )
        )
    )
    hminus_one = float(
        np.sqrt(
            np.sum(
                remainder_coefficients**2
                / (1.0 + degree_values * (degree_values + 1.0))
            )
        )
    )
    norm_values = np.array(
        [
            absolute,
            dominant_norm,
            population_norm,
            cross_norm,
            diagonal_norm,
            excited_cross_norm,
            hminus_half,
            hminus_one,
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(norm_values)):
        raise ValueError("the endpoint norms must be finite")
    norm_scale = max(1.0, *np.abs(norm_values))
    norm_budget = float(
        256.0 * np.finfo(float).eps * max(1, mode_count**2) * norm_scale
    )
    if dominant_norm <= norm_budget or population_norm <= norm_budget:
        raise ValueError("an endpoint L2 normalization is unresolved")
    if abs(float(remainder_coefficients[0])) > (
        remainder.coefficient_budget + norm_budget
    ):
        raise ValueError("the endpoint population remainder violates P0 closure")

    epsilon = float(tail_gap / spacing)
    r01 = float(chapter5_wlc_population_kernel_r01(tail_gap, spacing))
    predicted_cross_relative = float(universal.relative_l2_amplitude * r01)
    predicted_cross_p2 = float(-3.0 * np.sqrt(5.0) * r01 / alpha)
    ratios = np.array(
        [
            absolute / dominant_norm,
            absolute / population_norm,
            cross_norm / dominant_norm,
            diagonal_norm / dominant_norm,
            excited_cross_norm / dominant_norm,
            (cross_norm / dominant_norm) / predicted_cross_relative,
            cross_coefficients[1] / predicted_cross_p2,
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(ratios)):
        raise ValueError("the endpoint profile ratios must be finite")
    ratio_budget = float(
        256.0
        * np.finfo(float).eps
        * max(1, mode_count**2)
        * max(1.0, *np.abs(ratios))
    )

    return Chapter5WLCPopulationBoundaryEndpoint(
        source_state_count=state_count,
        source_mode_count=mode_count,
        source_maximum_degree=expected_degree,
        degrees=_readonly_int(degrees),
        fixed_degrees=_readonly_int(degrees[1:4]),
        localization_parameter=alpha,
        tail_gap=tail_gap,
        top_two_even_spacing=spacing,
        epsilon=epsilon,
        r01=r01,
        absolute_l2=absolute,
        dominant_l2=dominant_norm,
        population_l2=population_norm,
        relative_dominant_l2=float(ratios[0]),
        relative_population_l2=float(ratios[1]),
        cross_relative_l2=float(ratios[2]),
        diagonal_relative_l2=float(ratios[3]),
        excited_cross_relative_l2=float(ratios[4]),
        hminus_half_norm=hminus_half,
        hminus_one_norm=hminus_one,
        fixed_remainder_coefficients=_readonly(remainder_coefficients[1:4]),
        fixed_cross_coefficients=_readonly(cross_coefficients[1:4]),
        predicted_cross_relative_l2=predicted_cross_relative,
        cross_profile_ratio=float(ratios[5]),
        predicted_cross_p2=predicted_cross_p2,
        fixed_p2_profile_ratio=float(ratios[6]),
        norm_budget=norm_budget,
        ratio_budget=ratio_budget,
        status="closed",
    )

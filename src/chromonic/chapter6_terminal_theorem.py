"""Exact high-degree identities for the Chapter 6 full-sphere WLC closure."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCTerminalCurvature,
)


@dataclass(frozen=True)
class Chapter6OnsagerTerminalSpectrum:
    """Closed-form even-degree spectrum of the half-range Onsager kernel."""

    degrees: np.ndarray
    eigenvalues: np.ndarray
    recurrence_ratios: np.ndarray
    scaled_eigenvalues: np.ndarray
    maximum_asymptotic_error: float
    status: str


@dataclass(frozen=True)
class Chapter6TerminalFactorization:
    """Exact terminal residual and curvature factorization diagnostics."""

    maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    onsager_eigenvalue: float
    segment_responses: np.ndarray
    observed_residual_responses: np.ndarray
    predicted_residual_responses: np.ndarray
    observed_raw_curvatures: np.ndarray
    predicted_raw_curvatures: np.ndarray
    observed_density_ratios: np.ndarray
    predicted_density_ratios: np.ndarray
    maximum_factorization_error: float
    factorization_tolerance: float
    closed: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _positive_even_degree(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise TypeError(f"{name} must be an integer")
    degree = int(value)
    if degree <= 0 or degree % 2:
        raise ValueError(f"{name} must be positive and even")
    return degree


def chapter6_onsager_even_eigenvalue_closed_form(degree: int) -> float:
    """Return the exact half-range Onsager eigenvalue for even degree >= 2."""

    even_degree = _positive_even_degree(degree, "degree")
    n = even_degree // 2
    log_magnitude = (
        math.log(math.pi)
        + math.lgamma(2 * n + 1)
        + math.lgamma(2 * n - 1)
        - (4 * n + 1) * math.log(2.0)
        - 2.0 * math.lgamma(n + 1)
        - math.lgamma(n)
        - math.lgamma(n + 2)
    )
    return -math.exp(log_magnitude)


def evaluate_chapter6_onsager_terminal_spectrum(
    maximum_degree: int,
    minimum_degree: int = 2,
) -> Chapter6OnsagerTerminalSpectrum:
    """Evaluate exact even eigenvalues and their terminal asymptotic scaling."""

    maximum = _positive_even_degree(maximum_degree, "maximum_degree")
    minimum = _positive_even_degree(minimum_degree, "minimum_degree")
    if maximum < minimum:
        raise ValueError("maximum_degree must be at least minimum_degree")

    degrees = np.arange(minimum, maximum + 1, 2, dtype=int)
    eigenvalues = np.asarray(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    recurrence_ratios = np.full(len(degrees), np.nan)
    for index, degree in enumerate(degrees[1:], start=1):
        n = int(degree) // 2
        recurrence_ratios[index] = (
            (2 * n - 3) * (2 * n - 1) / (4.0 * n * (n + 1))
        )
    scaled = -(degrees.astype(float) ** 3) * eigenvalues
    final_quarter_start = 3 * len(degrees) // 4
    maximum_error = float(
        np.max(np.abs(scaled[final_quarter_start:] - 1.0))
    )
    arrays = (eigenvalues, recurrence_ratios, scaled)
    if any(np.any(~np.isfinite(values[~np.isnan(values)])) for values in arrays):
        raise ValueError("Onsager terminal spectrum must be finite")
    return Chapter6OnsagerTerminalSpectrum(
        degrees=_readonly(degrees),
        eigenvalues=_readonly(eigenvalues),
        recurrence_ratios=_readonly(recurrence_ratios),
        scaled_eigenvalues=_readonly(scaled),
        maximum_asymptotic_error=maximum_error,
        status="chapter6_onsager_terminal_spectrum_evaluated",
    )


def evaluate_chapter6_terminal_factorization(
    terminal: Chapter6SphericalWLCTerminalCurvature,
    factorization_tolerance: float = 2e-8,
) -> Chapter6TerminalFactorization:
    """Certify the exact one-dimensional terminal residual identity."""

    if not isinstance(terminal, Chapter6SphericalWLCTerminalCurvature):
        raise TypeError(
            "terminal must be a Chapter6SphericalWLCTerminalCurvature"
        )
    tolerance = float(factorization_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("factorization_tolerance must be finite and positive")

    degree = int(terminal.maximum_degree)
    if degree <= 2:
        raise ValueError("terminal maximum degree must be greater than two")
    if degree % 2:
        raise ValueError("terminal maximum degree must be even")
    if degree != int(terminal.source.state.basis.maximum_degree):
        raise ValueError("terminal degree and source basis must agree")

    density = float(terminal.source.state.target_molecular_density)
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("terminal molecular density must be finite and positive")
    excluded_scale = float(
        terminal.source.state.geometry.angular_excluded_scale
    )
    if not math.isfinite(excluded_scale) or excluded_scale < 0.0:
        raise ValueError("terminal angular excluded scale must be finite")

    segment = np.asarray(terminal.segment_responses, dtype=float)
    observed_residual = np.asarray(terminal.residual_responses, dtype=float)
    observed_raw = np.asarray(terminal.raw_curvatures, dtype=float)
    observed_ratio = np.asarray(terminal.density_ratios, dtype=float)
    arrays = (segment, observed_residual, observed_raw, observed_ratio)
    if any(values.shape != (2,) for values in arrays):
        raise ValueError("terminal signed-pair arrays must have shape (2,)")
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("terminal factorization inputs must be finite")
    if np.any(segment == 0.0):
        raise ValueError("terminal segment responses must be nonzero")

    eigenvalue = chapter6_onsager_even_eigenvalue_closed_form(degree)
    predicted_residual = (
        1.0 - 2.0 * excluded_scale * density * eigenvalue * segment
    )
    predicted_raw = -density * segment * predicted_residual
    predicted_ratio = predicted_residual.copy()
    errors = np.concatenate(
        [
            np.abs(predicted_residual - observed_residual),
            np.abs(predicted_raw - observed_raw),
            np.abs(predicted_ratio - observed_ratio),
        ]
    )
    maximum_error = float(np.max(errors))
    closed = bool(maximum_error <= tolerance)
    return Chapter6TerminalFactorization(
        maximum_degree=degree,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        onsager_eigenvalue=eigenvalue,
        segment_responses=_readonly(segment),
        observed_residual_responses=_readonly(observed_residual),
        predicted_residual_responses=_readonly(predicted_residual),
        observed_raw_curvatures=_readonly(observed_raw),
        predicted_raw_curvatures=_readonly(predicted_raw),
        observed_density_ratios=_readonly(observed_ratio),
        predicted_density_ratios=_readonly(predicted_ratio),
        maximum_factorization_error=maximum_error,
        factorization_tolerance=tolerance,
        closed=closed,
        status=(
            "chapter6_terminal_factorization_closed"
            if closed
            else "chapter6_terminal_factorization_not_closed"
        ),
    )

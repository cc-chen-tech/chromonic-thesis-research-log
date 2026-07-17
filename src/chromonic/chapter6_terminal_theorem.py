"""Exact high-degree identities for the Chapter 6 full-sphere WLC closure."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Chapter6OnsagerTerminalSpectrum:
    """Closed-form even-degree spectrum of the half-range Onsager kernel."""

    degrees: np.ndarray
    eigenvalues: np.ndarray
    recurrence_ratios: np.ndarray
    scaled_eigenvalues: np.ndarray
    maximum_asymptotic_error: float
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

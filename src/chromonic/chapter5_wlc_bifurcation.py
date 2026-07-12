"""Analytic isotropic bifurcation theory for the annealed Chapter 5 WLC."""

from __future__ import annotations

import numpy as np


def wlc_single_chain_susceptibility(
    lengths: np.ndarray,
    angular_degree: int,
    persistence_length: float,
) -> np.ndarray:
    """Return the zero-field segment response to one Legendre field mode."""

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

    relaxation_rate = (
        float(angular_degree * (angular_degree + 1))
        / (2.0 * persistence)
    )
    scaled_lengths = relaxation_rate * contours
    response_ratio = np.empty_like(scaled_lengths)
    small = scaled_lengths < 1e-3
    x = scaled_lengths[small]
    response_ratio[small] = (
        1.0
        - x / 3.0
        + x**2 / 12.0
        - x**3 / 60.0
        + x**4 / 360.0
    )
    x = scaled_lengths[~small]
    response_ratio[~small] = 2.0 * (x + np.expm1(-x)) / x**2
    return contours * response_ratio

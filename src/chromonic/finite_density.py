"""Finite-density correction scaffolds for chromonic aggregate models."""

from __future__ import annotations

import numpy as np


def parsons_lee_scale(packing_fraction: float) -> float:
    """Return the standard Parsons-Lee excluded-volume rescaling factor.

    The current project uses this as a dimensionless finite-density scaffold:

        G(phi) = (1 - 3 phi / 4) / (1 - phi)^2

    It equals one at zero packing fraction and grows as the system becomes less
    dilute.
    """

    packing_fraction = float(packing_fraction)
    if not np.isfinite(packing_fraction) or packing_fraction < 0.0 or packing_fraction >= 1.0:
        raise ValueError("packing_fraction must be finite and satisfy 0 <= phi < 1")
    return float((1.0 - 3.0 * packing_fraction / 4.0) / (1.0 - packing_fraction) ** 2)


def packing_fraction_for_parsons_lee_excess_scale(
    target_excess_scale: float,
    tolerance: float = 1e-12,
) -> float:
    """Invert `parsons_lee_scale(phi) - 1` for a nonnegative target."""

    target_excess_scale = float(target_excess_scale)
    tolerance = float(tolerance)
    if not np.isfinite(target_excess_scale) or target_excess_scale < 0.0:
        raise ValueError("target_excess_scale must be finite and nonnegative")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if target_excess_scale == 0.0:
        return 0.0

    low = 0.0
    high = 1.0 - np.finfo(float).eps
    for _ in range(200):
        mid = 0.5 * (low + high)
        excess_scale = parsons_lee_scale(mid) - 1.0
        if abs(excess_scale - target_excess_scale) <= tolerance:
            return float(mid)
        if excess_scale < target_excess_scale:
            low = mid
        else:
            high = mid
    return float(0.5 * (low + high))


def parsons_lee_quadratic_log_factors(
    lengths: np.ndarray,
    packing_fraction: float,
    strength: float = 1.0,
    length_scale: float = 1.0,
) -> np.ndarray:
    """Map Parsons-Lee excess density scaling to a length-dependent log factor.

    This is not yet a complete Parsons-Lee free energy. It is a calibrated
    bridge between the successful diagnostic `q l^2` control and a finite-density
    knob that vanishes in the dilute limit:

        log_factor_l = strength * (G(phi) - 1) * (l / length_scale)^2
    """

    lengths = np.asarray(lengths, dtype=float)
    strength = float(strength)
    length_scale = float(length_scale)
    if lengths.ndim != 1 or len(lengths) < 1:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if not np.isfinite(strength):
        raise ValueError("strength must be finite")
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be finite and positive")

    excess_scale = parsons_lee_scale(packing_fraction) - 1.0
    scaled_lengths = lengths / length_scale
    return strength * excess_scale * scaled_lengths**2

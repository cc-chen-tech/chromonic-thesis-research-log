"""Length-dependent aggregate free-energy correction scaffolds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class AffineLengthProjection:
    """Projection of a length-dependent vector onto span{1, l}."""

    basis_names: Tuple[str, ...]
    coefficients: np.ndarray
    projected: np.ndarray
    residuals: np.ndarray
    max_residual: float


def _validate_length_values(lengths: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    values = np.asarray(values, dtype=float)
    if lengths.ndim != 1 or len(lengths) < 2:
        raise ValueError("lengths must contain at least two one-dimensional entries")
    if values.shape != lengths.shape:
        raise ValueError("values must match lengths")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite")
    return lengths, values


def affine_length_projection(lengths: np.ndarray, values: np.ndarray) -> AffineLengthProjection:
    """Project `values_l` onto constant plus linear-in-length components."""

    lengths, values = _validate_length_values(lengths, values)
    basis = np.vstack([np.ones_like(lengths), lengths]).T
    coefficients, *_ = np.linalg.lstsq(basis, values, rcond=None)
    projected = basis @ coefficients
    residuals = values - projected
    return AffineLengthProjection(
        basis_names=("1", "l"),
        coefficients=coefficients,
        projected=projected,
        residuals=residuals,
        max_residual=float(np.max(np.abs(residuals))),
    )


def remove_affine_length_gauge(lengths: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Remove constant and linear-in-length components from a correction shape."""

    return affine_length_projection(lengths, values).residuals


def power_law_length_log_factors(
    lengths: np.ndarray,
    amplitude: float,
    exponent: float,
    length_scale: float = 1.0,
    remove_affine_gauge: bool = False,
) -> np.ndarray:
    """Return `amplitude * (l / length_scale) ** exponent` log factors.

    When `remove_affine_gauge` is true, the constant and linear-in-length
    components are subtracted. Those components are gauge-like in the current
    finite length law: constant shifts affect the common normalization and
    linear shifts can be absorbed by the `lambda_1` constraint.
    """

    lengths = np.asarray(lengths, dtype=float)
    amplitude = float(amplitude)
    exponent = float(exponent)
    length_scale = float(length_scale)
    if lengths.ndim != 1 or len(lengths) < 2:
        raise ValueError("lengths must contain at least two one-dimensional entries")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    if not np.isfinite(exponent):
        raise ValueError("exponent must be finite")
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be finite and positive")

    values = amplitude * (lengths / length_scale) ** exponent
    if remove_affine_gauge:
        return remove_affine_length_gauge(lengths, values)
    return values


def _scale_gauge_free_shape(
    lengths: np.ndarray,
    shape: np.ndarray,
    max_abs_log_factor: float,
) -> np.ndarray:
    max_abs_log_factor = float(max_abs_log_factor)
    if not np.isfinite(max_abs_log_factor) or max_abs_log_factor < 0.0:
        raise ValueError("max_abs_log_factor must be finite and nonnegative")
    lengths, shape = _validate_length_values(lengths, shape)
    if max_abs_log_factor == 0.0:
        return np.zeros_like(lengths)

    gauge_free = remove_affine_length_gauge(lengths, shape)
    max_abs_shape = float(np.max(np.abs(gauge_free)))
    if max_abs_shape <= 1e-12:
        return np.zeros_like(gauge_free)
    return max_abs_log_factor * gauge_free / max_abs_shape


def bounded_gauge_free_power_law_log_factors(
    lengths: np.ndarray,
    exponent: float,
    max_abs_log_factor: float,
    length_scale: float = 1.0,
) -> np.ndarray:
    """Return a gauge-free power-law shape scaled to a maximum absolute value.

    This parameterization separates shape from magnitude. It is useful for
    scans where unconstrained amplitudes can create enormous log-factor swings
    and collapse the aggregate distribution.
    """

    raw_shape = power_law_length_log_factors(
        lengths,
        amplitude=1.0,
        exponent=exponent,
        length_scale=length_scale,
        remove_affine_gauge=False,
    )
    return _scale_gauge_free_shape(lengths, raw_shape, max_abs_log_factor)


def bounded_gauge_free_saturating_log_factors(
    lengths: np.ndarray,
    screening_length: float,
    max_abs_log_factor: float,
) -> np.ndarray:
    """Return bounded gauge-free `1 - exp(-l / screening_length)` factors.

    The saturating shape is a first scaffold for finite-length, screened
    electrostatic, or crowding corrections that have a characteristic length
    scale instead of growing as an unbounded power law.
    """

    lengths = np.asarray(lengths, dtype=float)
    screening_length = float(screening_length)
    if lengths.ndim != 1 or len(lengths) < 2:
        raise ValueError("lengths must contain at least two one-dimensional entries")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if not np.isfinite(screening_length) or screening_length <= 0.0:
        raise ValueError("screening_length must be finite and positive")

    raw_shape = 1.0 - np.exp(-lengths / screening_length)
    return _scale_gauge_free_shape(lengths, raw_shape, max_abs_log_factor)

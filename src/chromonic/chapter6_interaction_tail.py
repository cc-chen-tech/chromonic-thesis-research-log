"""Analytic interaction-weighted tail bounds for the Chapter 6 WLC Hessian."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@dataclass(frozen=True)
class Chapter6OnsagerWeightedTailBound:
    """Exact partial Onsager tail plus a rigorous inverse-cube remainder."""

    maximum_degree: int
    terminal_degree: int
    degrees: np.ndarray
    eigenvalues: np.ndarray
    weighted_terms: np.ndarray
    partial_weighted_tail: float
    analytic_remainder_bound: float
    recurrence_tail_upper_bound: float
    universal_tail_upper_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6AnnealedSecondMomentBound:
    """Second chain-length moment envelope from the largest geometric ratio."""

    molecular_density: float
    tail_exponent: float
    dominant_ratio: float
    second_length_moment_upper_bound: float
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer at least {minimum}")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def chapter6_onsager_weighted_tail_bound(
    maximum_degree: int,
    terminal_degree: int = 4096,
) -> Chapter6OnsagerWeightedTailBound:
    """Bound ``sum_{even l>L} (2l+1)(-kappa_l)`` without a fitted tail."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    terminal = _even_degree(terminal_degree, "terminal_degree")
    if terminal <= maximum:
        raise ValueError("terminal_degree must be greater than maximum_degree")

    degrees = np.arange(maximum + 2, terminal + 1, 2, dtype=int)
    eigenvalues = np.asarray(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    weighted_terms = (2.0 * degrees.astype(float) + 1.0) * (-eigenvalues)
    partial = float(np.sum(weighted_terms))
    remainder = float(1.0 / terminal + 1.0 / (4.0 * terminal**2))
    recurrence_upper = float(partial + remainder)
    universal_upper = float(
        1.0 / maximum + 1.0 / (4.0 * maximum**2)
    )
    inverse_cube_defects = (-eigenvalues) - degrees.astype(float) ** -3
    scalars = (partial, remainder, recurrence_upper, universal_upper)
    if any(not math.isfinite(value) for value in scalars):
        raise ValueError("derived Onsager tail bounds must be finite")
    allowance = float(
        512.0
        * np.finfo(float).eps
        * max(1, len(degrees))
        * max(1.0, *(abs(value) for value in scalars))
    )
    closed = bool(
        np.all(np.isfinite(eigenvalues))
        and np.all(eigenvalues < 0.0)
        and np.all(weighted_terms > 0.0)
        and np.all(inverse_cube_defects <= allowance)
        and partial > 0.0
        and remainder > 0.0
        and partial < recurrence_upper
        and recurrence_upper <= universal_upper + allowance
    )
    return Chapter6OnsagerWeightedTailBound(
        maximum_degree=maximum,
        terminal_degree=terminal,
        degrees=_readonly(degrees),
        eigenvalues=_readonly(eigenvalues),
        weighted_terms=_readonly(weighted_terms),
        partial_weighted_tail=partial,
        analytic_remainder_bound=remainder,
        recurrence_tail_upper_bound=recurrence_upper,
        universal_tail_upper_bound=universal_upper,
        closed=closed,
        status=(
            "chapter6_onsager_weighted_tail_bound_closed"
            if closed
            else "chapter6_onsager_weighted_tail_bound_not_closed"
        ),
    )


def chapter6_annealed_second_moment_bound(
    molecular_density: float,
    tail_exponent: float,
) -> Chapter6AnnealedSecondMomentBound:
    """Apply ``M2 <= M(1+r)/(1-r)`` for ``r=exp(tau)<1``."""

    density = _positive_real(molecular_density, "molecular_density")
    if isinstance(tail_exponent, (bool, np.bool_)) or not isinstance(
        tail_exponent,
        (Real, np.integer, np.floating),
    ):
        raise TypeError("tail_exponent must be a finite negative real scalar")
    exponent = float(tail_exponent)
    if not math.isfinite(exponent) or exponent >= 0.0:
        raise ValueError("tail_exponent must be a finite negative real scalar")
    ratio = float(math.exp(exponent))
    second_upper = float(density * (1.0 + ratio) / (1.0 - ratio))
    if (
        not math.isfinite(ratio)
        or not 0.0 <= ratio < 1.0
        or not math.isfinite(second_upper)
        or second_upper <= 0.0
    ):
        raise ValueError("derived annealed second-moment bound must be finite")
    return Chapter6AnnealedSecondMomentBound(
        molecular_density=density,
        tail_exponent=exponent,
        dominant_ratio=ratio,
        second_length_moment_upper_bound=second_upper,
        status="chapter6_annealed_second_moment_bound_closed",
    )

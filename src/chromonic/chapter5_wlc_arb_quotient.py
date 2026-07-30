"""Arb interval LDL certificates for finite Chapter 5 quotient matrices."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCArbFiniteQuotientCertificate:
    """Positive-definiteness certificate for one displayed binary64 matrix.

    The certificate encloses the supplied matrix entries and Arb LDL
    recurrence.  It deliberately does not enclose the upstream construction
    of that matrix from a WLC stationary source or a continuum Goldstone
    quotient.
    """

    dimension: int
    precision_bits: int
    input_ulps: int
    trial_lower_bound: float
    certified_lower_bound: float
    minimum_pivot_lower_bound: float
    maximum_pivot_radius: float
    first_failed_pivot: int | None
    binary64_entries_enclosed: bool
    shifted_ldlt_positive: bool
    binary64_quotient_lower_bound_certified: bool
    upstream_finite_operator_enclosed: bool
    continuum_source_enclosed: bool
    continuum_goldstone_quotient_enclosed: bool
    continuum_coercivity: bool
    status: str


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive_integer(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an integer")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return integer


def _validated_symmetric_matrix(matrix: object) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not values.size:
        raise ValueError("matrix must be a nonempty square array")
    if np.any(~np.isfinite(values)):
        raise ValueError("matrix entries must be finite")
    if not np.array_equal(values, values.T):
        raise ValueError("matrix must be exactly symmetric before Arb enclosure")
    return np.array(values, dtype=float, copy=True)


def _symmetric_entry_balls(
    values: np.ndarray,
    input_ulps: int,
) -> tuple[list[list[Any]], bool]:
    dimension = len(values)
    entries: list[list[Any]] = [
        [None for _ in range(dimension)] for _ in range(dimension)
    ]
    enclosed = True
    for row in range(dimension):
        for column in range(row + 1):
            scalar = float(values[row, column])
            ball = chapter6_enclose_binary64(scalar, input_ulps)
            entries[row][column] = ball
            entries[column][row] = ball
            enclosed = bool(
                enclosed
                and float(ball.lower()) <= scalar <= float(ball.upper())
            )
    return entries, enclosed


def evaluate_chapter5_wlc_arb_finite_quotient(
    matrix: object,
    *,
    trial_lower_bound: float,
    precision_bits: int = 128,
    input_ulps: int = 1,
) -> Chapter5WLCArbFiniteQuotientCertificate:
    """Certify ``matrix - trial_lower_bound I`` by interval LDL recurrence."""

    values = _validated_symmetric_matrix(matrix)
    trial = _finite_real(trial_lower_bound, "trial_lower_bound")
    precision = _positive_integer(precision_bits, "precision_bits", 64)
    ulps = _positive_integer(input_ulps, "input_ulps", 1)
    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        entries, entries_enclosed = _symmetric_entry_balls(values, ulps)
        shift = chapter6_enclose_binary64(trial, ulps)
        dimension = len(values)
        lower = [[arb(0) for _ in range(dimension)] for _ in range(dimension)]
        pivots: list[Any] = []
        first_failed: int | None = None
        for row in range(dimension):
            pivot = entries[row][row] - shift
            for column in range(row):
                factor = lower[row][column]
                pivot -= factor * factor * pivots[column]
            pivots.append(pivot)
            if not pivot.is_finite() or float(pivot.lower()) <= 0.0:
                first_failed = row
                break
            lower[row][row] = arb(1)
            for target in range(row + 1, dimension):
                numerator = entries[target][row]
                for column in range(row):
                    numerator -= (
                        lower[target][column]
                        * lower[row][column]
                        * pivots[column]
                    )
                lower[target][row] = numerator / pivot

        pivot_lowers = [float(value.lower()) for value in pivots]
        pivot_radii = [float(value.rad()) for value in pivots]
        minimum_pivot = min(pivot_lowers, default=math.nan)
        maximum_radius = max(pivot_radii, default=math.nan)
        positive = bool(
            entries_enclosed
            and first_failed is None
            and len(pivots) == dimension
            and minimum_pivot > 0.0
        )
        return Chapter5WLCArbFiniteQuotientCertificate(
            dimension=dimension,
            precision_bits=precision,
            input_ulps=ulps,
            trial_lower_bound=trial,
            certified_lower_bound=trial if positive else math.nan,
            minimum_pivot_lower_bound=minimum_pivot,
            maximum_pivot_radius=maximum_radius,
            first_failed_pivot=first_failed,
            binary64_entries_enclosed=entries_enclosed,
            shifted_ldlt_positive=positive,
            binary64_quotient_lower_bound_certified=positive,
            upstream_finite_operator_enclosed=False,
            continuum_source_enclosed=False,
            continuum_goldstone_quotient_enclosed=False,
            continuum_coercivity=False,
            status=(
                "arb_binary64_quotient_lower_bound_certified"
                if positive
                else "arb_binary64_quotient_lower_bound_not_certified"
            ),
        )
    finally:
        ctx.prec = previous_precision

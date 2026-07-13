"""Axisymmetric even-Legendre heat-kernel resolution for the WLC boundary layer.

This module certifies the leading axisymmetric angular-resolution law only.  It
does not establish full-S2 convergence or a nonlinear binodal error bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

__all__ = [
    "Chapter5WLCModalBoundaryLayer",
    "Chapter5WLCModalTail",
    "evaluate_chapter5_wlc_modal_tail",
]

_LOG_MIN_SUBNORMAL = math.log(float(np.nextafter(0.0, 1.0)))
_LOG_MAX_FLOAT = math.log(float(np.finfo(float).max))


def _finite_positive(value: float, name: str) -> float:
    """Normalize one finite positive scalar control."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and positive")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


def _nonnegative_even_degree(value: int, name: str) -> int:
    """Require an exactly representable even Legendre degree."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative even integer")
    degree = int(value)
    if degree < 0 or degree % 2 or degree > np.iinfo(np.int64).max:
        raise ValueError(f"{name} must be a nonnegative even integer")
    return degree


def _positive_integer(value: int, name: str) -> int:
    """Require a positive integer work bound."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return normalized


@dataclass(frozen=True)
class Chapter5WLCModalBoundaryLayer:
    """One axisymmetric even-Legendre heat-kernel state at fixed persistence."""

    persistence_length: float
    localization_parameter: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "persistence_length",
            _finite_positive(self.persistence_length, "persistence_length"),
        )
        object.__setattr__(
            self,
            "localization_parameter",
            _finite_positive(
                self.localization_parameter,
                "localization_parameter",
            ),
        )

    def heat_kernel_coefficient(self, degree: int) -> float:
        """Return the even-Legendre heat-kernel moment ``S_l``."""

        degree = _nonnegative_even_degree(degree, "degree")
        exponent = -0.25 * float(degree) * float(degree + 1)
        exponent /= self.localization_parameter
        return math.exp(exponent)


@dataclass(frozen=True)
class Chapter5WLCModalTail:
    """Log-space positive-term certificate for one even-Legendre truncation tail.

    ``remaining_tail_bound`` bounds the whole unaccumulated remainder sum after
    the finite sums.  Float-space norm values can be zero only because they
    underflow; their corresponding finite log fields retain the certificate.
    A false ``converged`` flag means the supplied work bound was exhausted.
    """

    persistence_length: float
    localization_parameter: float
    maximum_degree: int
    total_norm: float
    omitted_norm: float
    relative_omitted_norm: float
    log_total_norm: float
    log_omitted_norm: float
    log_relative_omitted_norm: float
    remaining_tail_bound: float
    log_remaining_tail_bound: float
    terms_evaluated: int
    converged: bool


def _logaddexp(left: float, right: float) -> float:
    """Return ``log(exp(left) + exp(right))`` without float-space underflow."""

    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    largest = max(left, right)
    return largest + math.log1p(math.exp(min(left, right) - largest))


def _float_from_log(log_value: float) -> float:
    """Project a log-space positive quantity to float without false finiteness."""

    if log_value == -math.inf or log_value < _LOG_MIN_SUBNORMAL:
        return 0.0
    if log_value > _LOG_MAX_FLOAT:
        return math.inf
    return math.exp(log_value)


def _log_successive_norm_ratio(
    degree: int,
    localization_parameter: float,
) -> float:
    """Return the log ratio ``log(term_(l+2) / term_l)`` for norm terms."""

    return (
        math.log(float(2 * degree + 5))
        - math.log(float(2 * degree + 1))
        - float(4 * degree + 6) / (2.0 * localization_parameter)
    )


def _log_remaining_norm_bound(
    degree: int,
    log_term: float,
    localization_parameter: float,
) -> float:
    """Bound the log remaining norm after the current term by a geometric sum."""

    log_ratio = _log_successive_norm_ratio(degree, localization_parameter)
    if log_ratio >= 0.0:
        return math.inf
    return log_term + log_ratio - math.log1p(-math.exp(log_ratio))


def _tail_certificate(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    cutoff: int,
    log_total: float,
    log_omitted: float,
    log_remainder: float,
    terms_evaluated: int,
    converged: bool,
) -> Chapter5WLCModalTail:
    """Project a complete log-space tail certificate into its immutable state."""

    log_relative = log_omitted - log_total
    return Chapter5WLCModalTail(
        persistence_length=boundary_layer.persistence_length,
        localization_parameter=boundary_layer.localization_parameter,
        maximum_degree=cutoff,
        total_norm=_float_from_log(log_total),
        omitted_norm=_float_from_log(log_omitted),
        relative_omitted_norm=_float_from_log(log_relative),
        log_total_norm=log_total,
        log_omitted_norm=log_omitted,
        log_relative_omitted_norm=log_relative,
        remaining_tail_bound=_float_from_log(log_remainder),
        log_remaining_tail_bound=log_remainder,
        terms_evaluated=terms_evaluated,
        converged=converged,
    )


def evaluate_chapter5_wlc_modal_tail(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    maximum_degree: int,
    summation_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
) -> Chapter5WLCModalTail:
    """Accumulate an axisymmetric even-spectrum tail with a log-space bound.

    The calculation terminates only once the remaining positive sum is below
    both an absolute tolerance and that tolerance times the accumulated norm.
    Float fields are projections of log-space sums, so an underflowed zero is
    representational only and cannot trigger convergence. The return value
    records an explicit non-convergence diagnostic when ``maximum_terms`` is
    insufficient for the requested controls.
    """

    if not isinstance(boundary_layer, Chapter5WLCModalBoundaryLayer):
        raise ValueError("boundary_layer must be a Chapter5WLCModalBoundaryLayer")
    cutoff = _nonnegative_even_degree(maximum_degree, "maximum_degree")
    tolerance = _finite_positive(summation_tolerance, "summation_tolerance")
    term_limit = _positive_integer(maximum_terms, "maximum_terms")

    log_tolerance = math.log(tolerance)
    degree = 0
    log_term = 0.0
    log_total = log_term
    log_omitted = -math.inf
    log_remainder = math.inf
    terms_evaluated = 1

    while terms_evaluated < term_limit:
        log_term += _log_successive_norm_ratio(
            degree,
            boundary_layer.localization_parameter,
        )
        degree += 2
        log_total = _logaddexp(log_total, log_term)
        if degree > cutoff:
            log_omitted = _logaddexp(log_omitted, log_term)
        terms_evaluated += 1
        log_remainder = _log_remaining_norm_bound(
            degree,
            log_term,
            boundary_layer.localization_parameter,
        )
        if (
            degree > cutoff
            and log_remainder <= log_tolerance
            and log_remainder <= log_tolerance + log_total
        ):
            return _tail_certificate(
                boundary_layer,
                cutoff,
                log_total,
                log_omitted,
                log_remainder,
                terms_evaluated,
                converged=True,
            )

    return _tail_certificate(
        boundary_layer,
        cutoff,
        log_total,
        log_omitted,
        log_remainder,
        terms_evaluated,
        converged=False,
    )

"""Heat-kernel modal tails for the high-rigidity Chapter 5 WLC boundary layer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np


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
    """One validated heat-kernel boundary layer at fixed persistence length."""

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
    """Positive-term certificate for one even-Legendre truncation tail.

    ``next_term_bound`` bounds every unaccumulated term after the finite sums.
    A false ``converged`` flag means the supplied work bound was exhausted.
    """

    persistence_length: float
    localization_parameter: float
    maximum_degree: int
    total_norm: float
    omitted_norm: float
    relative_omitted_norm: float
    next_term_bound: float
    terms_evaluated: int
    converged: bool


def _successive_norm_ratio(degree: int, localization_parameter: float) -> float:
    """Return ``term_(l+2) / term_l`` for positive even-spectrum norm terms."""

    numerator = float(2 * degree + 5)
    denominator = float(2 * degree + 1)
    exponent = -float(4 * degree + 6) / (2.0 * localization_parameter)
    return numerator / denominator * math.exp(exponent)


def _remaining_norm_bound(
    degree: int,
    term: float,
    localization_parameter: float,
) -> float:
    """Bound the geometric-majorized norm remaining after the current term."""

    ratio = _successive_norm_ratio(degree, localization_parameter)
    if ratio >= 1.0:
        return math.inf
    next_term = term * ratio
    if next_term == 0.0:
        return 0.0
    denominator = 1.0 - ratio
    bound = next_term / denominator
    return bound if math.isfinite(bound) else math.inf


def evaluate_chapter5_wlc_modal_tail(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    maximum_degree: int,
    summation_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
) -> Chapter5WLCModalTail:
    """Accumulate the exact positive even-spectrum tail with a remainder bound.

    The calculation terminates only once the unaccumulated positive remainder
    is below both an absolute tolerance and that tolerance times the accumulated
    norm.  The return value records an explicit non-convergence diagnostic when
    ``maximum_terms`` is insufficient for the requested controls.
    """

    if not isinstance(boundary_layer, Chapter5WLCModalBoundaryLayer):
        raise ValueError("boundary_layer must be a Chapter5WLCModalBoundaryLayer")
    cutoff = _nonnegative_even_degree(maximum_degree, "maximum_degree")
    tolerance = _finite_positive(summation_tolerance, "summation_tolerance")
    term_limit = _positive_integer(maximum_terms, "maximum_terms")

    degree = 0
    term = 1.0
    total = term
    omitted = 0.0
    remainder = math.inf
    terms_evaluated = 1

    while terms_evaluated < term_limit:
        ratio = _successive_norm_ratio(
            degree,
            boundary_layer.localization_parameter,
        )
        degree += 2
        term *= ratio
        total += term
        if degree > cutoff:
            omitted += term
        terms_evaluated += 1
        remainder = _remaining_norm_bound(
            degree,
            term,
            boundary_layer.localization_parameter,
        )
        if (
            degree > cutoff
            and remainder <= tolerance
            and remainder <= tolerance * total
        ):
            return Chapter5WLCModalTail(
                persistence_length=boundary_layer.persistence_length,
                localization_parameter=boundary_layer.localization_parameter,
                maximum_degree=cutoff,
                total_norm=total,
                omitted_norm=omitted,
                relative_omitted_norm=omitted / total,
                next_term_bound=remainder,
                terms_evaluated=terms_evaluated,
                converged=True,
            )

    return Chapter5WLCModalTail(
        persistence_length=boundary_layer.persistence_length,
        localization_parameter=boundary_layer.localization_parameter,
        maximum_degree=cutoff,
        total_norm=total,
        omitted_norm=omitted,
        relative_omitted_norm=omitted / total,
        next_term_bound=remainder,
        terms_evaluated=terms_evaluated,
        converged=False,
    )

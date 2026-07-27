"""Trace enclosure for the complete fixed-mass high-angular response block."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCHighBlockTraceCertificate:
    """Positive-block trace bound assembled from explicit diagonal responses."""

    high_degrees: tuple[int, ...]
    normalized_diagonal_response_uppers: tuple[float, ...]
    generator_weight_square_uppers: tuple[float, ...]
    explicit_weight_square_sum_upper: float
    total_weight_square_sum_upper: float
    projection_tail_normalized_response_upper: float
    explicit_diagonal_trace_upper: float
    projection_tail_trace_upper: float
    complete_high_response_upper: float
    every_explicit_diagonal_enclosed: bool
    total_weight_tail_enclosed: bool
    projection_tail_enclosed: bool
    positive_fixed_mass_response_certified: bool
    high_block_trace_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_degrees
            and self.explicit_weight_square_sum_upper
            <= self.total_weight_square_sum_upper
            and self.complete_high_response_upper >= 0.0
            and self.every_explicit_diagonal_enclosed
            and self.total_weight_tail_enclosed
            and self.projection_tail_enclosed
            and self.positive_fixed_mass_response_certified
            and self.high_block_trace_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter5_wlc_high_block_trace_enclosed"
        )


def _positive_even_degrees(values: object) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("high_degrees must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("high_degrees must be a sequence") from error
    if not raw:
        raise ValueError("high_degrees must be nonempty")
    degrees = []
    for index, value in enumerate(raw):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (Integral, np.integer),
        ):
            raise TypeError(f"high_degrees[{index}] must be an even integer")
        degree = int(value)
        if degree < 2 or degree % 2:
            raise ValueError(
                f"high_degrees[{index}] must be a positive even integer"
            )
        degrees.append(degree)
    result = tuple(degrees)
    if result != tuple(range(result[0], result[-1] + 1, 2)):
        raise ValueError("high_degrees must be a contiguous even sequence")
    return result


def _nonnegative_sequence(values: object, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error
    result = []
    for index, value in enumerate(raw):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (Real, np.integer, np.floating),
        ):
            raise TypeError(f"{name}[{index}] must be a finite real scalar")
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError(
                f"{name}[{index}] must be finite and nonnegative"
            )
        result.append(scalar)
    return tuple(result)


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return scalar


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def certify_chapter5_wlc_high_block_trace(
    *,
    high_degrees: object,
    normalized_diagonal_response_uppers: object,
    generator_weight_square_uppers: object,
    total_weight_square_sum_upper: float,
    projection_tail_normalized_response_upper: float,
    every_explicit_diagonal_enclosed: bool,
    total_weight_tail_enclosed: bool,
    projection_tail_enclosed: bool,
    positive_fixed_mass_response_certified: bool,
) -> Chapter5WLCHighBlockTraceCertificate:
    """Bound a positive high block by its trace.

    In interaction-energy coordinates the high-block response is a positive
    fixed-mass covariance Schur complement.  Its operator norm is therefore
    no larger than its trace.  If ``q_l^2`` is the generator weight of degree
    ``l`` and ``C_l`` encloses the normalized diagonal response, the explicit
    trace is bounded by ``sum_l q_l^2 C_l``.  A uniform projection-exterior
    response ``C_tail`` contributes at most ``C_tail sum_l q_l^2`` over the
    complete infinite high sector.
    """

    degrees = _positive_even_degrees(high_degrees)
    responses = _nonnegative_sequence(
        normalized_diagonal_response_uppers,
        "normalized_diagonal_response_uppers",
    )
    weights = _nonnegative_sequence(
        generator_weight_square_uppers,
        "generator_weight_square_uppers",
    )
    if len(responses) != len(degrees) or len(weights) != len(degrees):
        raise ValueError(
            "responses and generator weights must match high_degrees"
        )
    total_weight = _nonnegative_real(
        total_weight_square_sum_upper,
        "total_weight_square_sum_upper",
    )
    tail_response = _nonnegative_real(
        projection_tail_normalized_response_upper,
        "projection_tail_normalized_response_upper",
    )
    flags = (
        _flag(
            every_explicit_diagonal_enclosed,
            "every_explicit_diagonal_enclosed",
        ),
        _flag(total_weight_tail_enclosed, "total_weight_tail_enclosed"),
        _flag(projection_tail_enclosed, "projection_tail_enclosed"),
        _flag(
            positive_fixed_mass_response_certified,
            "positive_fixed_mass_response_certified",
        ),
    )

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        explicit_weight_d = sum(
            (Decimal.from_float(value) for value in weights),
            Decimal(0),
        )
        total_weight_d = Decimal.from_float(total_weight)
        if explicit_weight_d > total_weight_d:
            raise ValueError(
                "explicit generator weights exceed the total high weight"
            )
        explicit_trace_d = sum(
            (
                Decimal.from_float(weight)
                * Decimal.from_float(response)
                for weight, response in zip(weights, responses)
            ),
            Decimal(0),
        )
        tail_trace_d = (
            total_weight_d * Decimal.from_float(tail_response)
        )
        complete_d = explicit_trace_d + tail_trace_d

    explicit_weight = _upper(explicit_weight_d)
    explicit_trace = _upper(explicit_trace_d)
    tail_trace = _upper(tail_trace_d)
    complete = _upper(complete_d)
    enclosed = bool(
        all(flags)
        and math.isfinite(explicit_trace)
        and explicit_trace >= 0.0
        and math.isfinite(tail_trace)
        and tail_trace >= 0.0
        and math.isfinite(complete)
        and complete >= explicit_trace
        and complete >= tail_trace
    )
    return Chapter5WLCHighBlockTraceCertificate(
        high_degrees=degrees,
        normalized_diagonal_response_uppers=responses,
        generator_weight_square_uppers=weights,
        explicit_weight_square_sum_upper=explicit_weight,
        total_weight_square_sum_upper=total_weight,
        projection_tail_normalized_response_upper=tail_response,
        explicit_diagonal_trace_upper=explicit_trace,
        projection_tail_trace_upper=tail_trace,
        complete_high_response_upper=complete,
        every_explicit_diagonal_enclosed=flags[0],
        total_weight_tail_enclosed=flags[1],
        projection_tail_enclosed=flags[2],
        positive_fixed_mass_response_certified=flags[3],
        high_block_trace_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_high_block_trace_enclosed"
            if enclosed
            else "chapter5_wlc_high_block_trace_open"
        ),
    )

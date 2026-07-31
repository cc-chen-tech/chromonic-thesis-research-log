"""Schur-trace enclosure for the high mass-multiplier gradient."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCHighMultiplierGradientTrace:
    """Complete high-gradient norm from positive Schur corrections."""

    high_degrees: tuple[int, ...]
    normalized_schur_correction_uppers: tuple[float, ...]
    generator_weight_square_uppers: tuple[float, ...]
    explicit_weight_square_sum_upper: float
    total_weight_square_sum_upper: float
    projection_tail_normalized_correction_upper: float
    explicit_correction_trace_upper: float
    projection_tail_correction_trace_upper: float
    complete_correction_trace_upper: float
    mass_susceptibility_lower: float
    high_multiplier_gradient_upper: float
    every_explicit_correction_enclosed: bool
    total_weight_tail_enclosed: bool
    projection_tail_enclosed: bool
    high_multiplier_gradient_enclosed: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_degrees
            and self.high_degrees
            == tuple(range(self.high_degrees[0], self.high_degrees[-1] + 1, 2))
            and len(self.normalized_schur_correction_uppers)
            == len(self.high_degrees)
            and len(self.generator_weight_square_uppers)
            == len(self.high_degrees)
            and self.explicit_weight_square_sum_upper
            <= self.total_weight_square_sum_upper
            and self.mass_susceptibility_lower > 0.0
            and self.complete_correction_trace_upper
            >= self.explicit_correction_trace_upper
            and self.complete_correction_trace_upper
            >= self.projection_tail_correction_trace_upper
            and self.high_multiplier_gradient_upper >= 0.0
            and self.every_explicit_correction_enclosed
            and self.total_weight_tail_enclosed
            and self.projection_tail_enclosed
            and self.high_multiplier_gradient_enclosed
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_high_multiplier_gradient_trace_enclosed"
        )


def _nonnegative_sequence(value: object, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    try:
        raw = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error
    result = []
    for index, item in enumerate(raw):
        if isinstance(item, (bool, np.bool_)) or not isinstance(
            item,
            (Real, np.integer, np.floating),
        ):
            raise TypeError(f"{name}[{index}] must be a finite real scalar")
        scalar = float(item)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError(f"{name}[{index}] must be finite and nonnegative")
        result.append(scalar)
    return tuple(result)


def _nonnegative(value: object, name: str) -> float:
    values = _nonnegative_sequence((value,), name)
    return values[0]


def _positive(value: object, name: str) -> float:
    scalar = _nonnegative(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _degrees(value: object) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError("high_degrees must be a sequence")
    try:
        raw = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("high_degrees must be a sequence") from error
    if not raw:
        raise ValueError("high_degrees must be nonempty")
    result = []
    for index, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(
            item,
            (Integral, np.integer),
        ):
            raise TypeError(f"high_degrees[{index}] must be an even integer")
        degree = int(item)
        if degree < 2 or degree % 2:
            raise ValueError(
                f"high_degrees[{index}] must be a positive even integer"
            )
        result.append(degree)
    degrees = tuple(result)
    if degrees != tuple(range(degrees[0], degrees[-1] + 1, 2)):
        raise ValueError("high_degrees must be a contiguous even sequence")
    return degrees


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    result = bool(value)
    if not result:
        raise ValueError(f"{name} must be true")
    return result


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def certify_chapter5_wlc_high_multiplier_gradient_trace(
    *,
    high_degrees: object,
    normalized_schur_correction_uppers: object,
    generator_weight_square_uppers: object,
    total_weight_square_sum_upper: float,
    projection_tail_normalized_correction_upper: float,
    mass_susceptibility_lower: float,
    every_explicit_correction_enclosed: bool,
    total_weight_tail_enclosed: bool,
    projection_tail_enclosed: bool,
) -> Chapter5WLCHighMultiplierGradientTrace:
    """Bound ``||D_x lambda||`` from the positive Schur correction.

    For the normalized fixed-mass Hessian,

    ``C_fixed = C_direct - chi * a a^T``,

    where ``a=D_x lambda`` and ``chi`` is the normalized positive mass
    susceptibility.  The removed term is positive.  Summing its enclosed
    diagonal over the high interaction-energy basis gives

    ``chi ||a_H||^2 <= trace_correction``.

    The projection-exterior correction is multiplied by the complete high
    generator weight.  This deliberately overcounts the explicit degrees but
    remains a directed upper bound and avoids subtracting uncertain weights.
    """

    degrees = _degrees(high_degrees)
    corrections = _nonnegative_sequence(
        normalized_schur_correction_uppers,
        "normalized_schur_correction_uppers",
    )
    weights = _nonnegative_sequence(
        generator_weight_square_uppers,
        "generator_weight_square_uppers",
    )
    if len(corrections) != len(degrees) or len(weights) != len(degrees):
        raise ValueError("corrections and weights must match high_degrees")
    total_weight = _nonnegative(
        total_weight_square_sum_upper,
        "total_weight_square_sum_upper",
    )
    tail_correction = _nonnegative(
        projection_tail_normalized_correction_upper,
        "projection_tail_normalized_correction_upper",
    )
    susceptibility = _positive(
        mass_susceptibility_lower,
        "mass_susceptibility_lower",
    )
    flags = (
        _flag(
            every_explicit_correction_enclosed,
            "every_explicit_correction_enclosed",
        ),
        _flag(total_weight_tail_enclosed, "total_weight_tail_enclosed"),
        _flag(projection_tail_enclosed, "projection_tail_enclosed"),
    )
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        explicit_weight = sum(
            (Decimal.from_float(value) for value in weights),
            Decimal(0),
        )
        total_weight_d = Decimal.from_float(total_weight)
        if explicit_weight > total_weight_d:
            raise ValueError(
                "explicit generator weights exceed the total high weight"
            )
        explicit_trace = sum(
            (
                Decimal.from_float(weight)
                * Decimal.from_float(correction)
                for weight, correction in zip(weights, corrections)
            ),
            Decimal(0),
        )
        tail_trace = total_weight_d * Decimal.from_float(tail_correction)
        complete_trace = explicit_trace + tail_trace
        gradient = (
            complete_trace / Decimal.from_float(susceptibility)
        ).sqrt()
    result = Chapter5WLCHighMultiplierGradientTrace(
        high_degrees=degrees,
        normalized_schur_correction_uppers=corrections,
        generator_weight_square_uppers=weights,
        explicit_weight_square_sum_upper=_upper(explicit_weight),
        total_weight_square_sum_upper=total_weight,
        projection_tail_normalized_correction_upper=tail_correction,
        explicit_correction_trace_upper=_upper(explicit_trace),
        projection_tail_correction_trace_upper=_upper(tail_trace),
        complete_correction_trace_upper=_upper(complete_trace),
        mass_susceptibility_lower=susceptibility,
        high_multiplier_gradient_upper=_upper(gradient),
        every_explicit_correction_enclosed=flags[0],
        total_weight_tail_enclosed=flags[1],
        projection_tail_enclosed=flags[2],
        high_multiplier_gradient_enclosed=True,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_high_multiplier_gradient_trace_enclosed",
    )
    if not result.closed:
        raise RuntimeError("high multiplier-gradient trace did not close")
    return result

"""Continuum transfer and occupation bounds for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_infinite import Chapter5WLCInfinitePhaseRoot


@dataclass(frozen=True)
class Chapter6BartaEigenvalueBound:
    """Continuum principal-eigenvalue upper bound from a positive trial."""

    source: Chapter5WLCInfinitePhaseRoot
    source_maximum_degree: int
    trial_parameter: float
    grid_points: int
    decimal_precision: int
    grid_nodes: np.ndarray
    trial_quotient_values: np.ndarray
    sampled_maximum: float
    field_absolute_bound: float
    field_derivative_bound: float
    trial_derivative_bound: float
    total_derivative_bound: float
    grid_lipschitz_allowance: float
    arithmetic_allowance: float
    eigenvalue_upper_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6HeatTraceBound:
    """Axisymmetric rotational heat-trace upper bound."""

    persistence_length: float
    smoothing_time: float
    terminal_degree: int
    decimal_precision: int
    summed_degrees: np.ndarray
    summands: np.ndarray
    partial_sum: float
    remainder_bound: float
    arithmetic_allowance: float
    trace_upper_bound: float
    closed: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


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


def _integer_at_least(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an integer at least {minimum}")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return integer


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    degree = _integer_at_least(value, name, minimum)
    if degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def _precision(value: object) -> int:
    return _integer_at_least(value, "decimal_precision", 30)


def _upper_float(value: Decimal) -> float:
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError("decimal upper bound could not be represented")
    return math.nextafter(scalar, math.inf)


def evaluate_chapter6_barta_eigenvalue_bound(
    root: Chapter5WLCInfinitePhaseRoot,
    trial_parameter: float = 4.5,
    grid_points: int = 20001,
    decimal_precision: int = 50,
) -> Chapter6BartaEigenvalueBound:
    """Enclose the continuum reference-generator principal eigenvalue."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    trial_value = _positive_real(trial_parameter, "trial_parameter")
    point_count = _integer_at_least(grid_points, "grid_points", 3)
    precision = _precision(decimal_precision)
    state = root.result.state
    persistence = _positive_real(
        state.propagator.persistence_length,
        "persistence_length",
    )
    degrees = np.asarray(state.basis.degrees[1:], dtype=int)
    field = np.asarray(state.field_coefficients, dtype=float)
    if field.shape != degrees.shape or np.any(~np.isfinite(field)):
        raise ValueError("source field and basis degrees must agree")
    maximum_degree = int(state.basis.maximum_degree)
    nodes = np.linspace(0.0, 1.0, point_count)
    values = np.empty(point_count)

    with localcontext() as context:
        context.prec = precision
        one = Decimal(1)
        two = Decimal(2)
        trial = Decimal.from_float(trial_value)
        persistence_decimal = Decimal.from_float(persistence)
        field_decimal = tuple(Decimal.from_float(float(value)) for value in field)
        normalized = tuple(
            Decimal(2 * int(degree) + 1).sqrt() for degree in degrees
        )
        denominator = Decimal(point_count - 1)
        sampled_maximum: Decimal | None = None
        for index in range(point_count):
            mu = Decimal(index) / denominator
            p_previous = one
            p_current = mu
            field_value = Decimal(0)
            field_index = 0
            for degree in range(1, maximum_degree):
                next_degree = degree + 1
                p_next = (
                    Decimal(2 * degree + 1) * mu * p_current
                    - Decimal(degree) * p_previous
                ) / Decimal(next_degree)
                if next_degree % 2 == 0:
                    field_value += (
                        field_decimal[field_index]
                        * normalized[field_index]
                        * p_next
                    )
                    field_index += 1
                p_previous, p_current = p_current, p_next
            mu_squared = mu * mu
            trial_quotient = (
                two * trial
                + (Decimal(4) * trial * trial - Decimal(6) * trial)
                * mu_squared
                - Decimal(4) * trial * trial * mu_squared * mu_squared
            ) / (two * persistence_decimal)
            quotient = trial_quotient - field_value
            values[index] = float(quotient)
            if sampled_maximum is None or quotient > sampled_maximum:
                sampled_maximum = quotient
        if sampled_maximum is None:
            raise RuntimeError("Barta grid did not contain any points")

        field_absolute = sum(
            abs(coefficient) * scale
            for coefficient, scale in zip(field_decimal, normalized)
        )
        field_derivative = sum(
            abs(coefficient)
            * scale
            * Decimal(int(degree) * (int(degree) + 1))
            / two
            for coefficient, scale, degree in zip(
                field_decimal,
                normalized,
                degrees,
            )
        )
        trial_derivative = (
            abs(Decimal(2) * (Decimal(4) * trial * trial - Decimal(6) * trial))
            + Decimal(16) * trial * trial
        ) / (two * persistence_decimal)
        total_derivative = field_derivative + trial_derivative
        grid_allowance = total_derivative / (
            two * Decimal(point_count - 1)
        )
        arithmetic_scale = max(
            one,
            abs(sampled_maximum),
            field_absolute,
            field_derivative,
            trial_derivative,
        )
        arithmetic_allowance = (
            Decimal(10) ** Decimal(-precision + 10)
        ) * arithmetic_scale
        eigenvalue_upper = (
            sampled_maximum + grid_allowance + arithmetic_allowance
        )

        sampled_float = float(sampled_maximum)
        field_absolute_float = _upper_float(field_absolute)
        field_derivative_float = _upper_float(field_derivative)
        trial_derivative_float = _upper_float(trial_derivative)
        total_derivative_float = _upper_float(total_derivative)
        grid_allowance_float = _upper_float(grid_allowance)
        arithmetic_allowance_float = _upper_float(arithmetic_allowance)
        eigenvalue_upper_float = _upper_float(eigenvalue_upper)

    diagnostics = (
        sampled_float,
        field_absolute_float,
        field_derivative_float,
        trial_derivative_float,
        total_derivative_float,
        grid_allowance_float,
        arithmetic_allowance_float,
        eigenvalue_upper_float,
    )
    closed = bool(
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics[1:])
        and math.isfinite(sampled_float)
        and eigenvalue_upper_float > sampled_float
        and total_derivative_float
        >= field_derivative_float + trial_derivative_float - 1e-12
    )
    return Chapter6BartaEigenvalueBound(
        source=root,
        source_maximum_degree=maximum_degree,
        trial_parameter=trial_value,
        grid_points=point_count,
        decimal_precision=precision,
        grid_nodes=_readonly(nodes),
        trial_quotient_values=_readonly(values),
        sampled_maximum=sampled_float,
        field_absolute_bound=field_absolute_float,
        field_derivative_bound=field_derivative_float,
        trial_derivative_bound=trial_derivative_float,
        total_derivative_bound=total_derivative_float,
        grid_lipschitz_allowance=grid_allowance_float,
        arithmetic_allowance=arithmetic_allowance_float,
        eigenvalue_upper_bound=eigenvalue_upper_float,
        closed=closed,
        status=(
            "chapter6_barta_eigenvalue_bound_closed"
            if closed
            else "chapter6_barta_eigenvalue_bound_not_closed"
        ),
    )


def evaluate_chapter6_heat_trace_bound(
    persistence_length: float,
    smoothing_time: float,
    terminal_degree: int = 80,
    decimal_precision: int = 50,
) -> Chapter6HeatTraceBound:
    """Enclose the even rotational heat trace by an all-degree tail."""

    persistence = _positive_real(persistence_length, "persistence_length")
    smoothing = _positive_real(smoothing_time, "smoothing_time")
    terminal = _even_degree(terminal_degree, "terminal_degree")
    precision = _precision(decimal_precision)
    degrees = np.arange(0, terminal + 1, 2, dtype=int)
    summands = np.empty(len(degrees))

    with localcontext() as context:
        context.prec = precision
        persistence_decimal = Decimal.from_float(persistence)
        smoothing_decimal = Decimal.from_float(smoothing)
        c = smoothing_decimal / persistence_decimal
        partial = Decimal(0)
        for index, degree in enumerate(degrees):
            degree_decimal = Decimal(int(degree))
            summand = Decimal(2 * int(degree) + 1) * (
                -c * degree_decimal * (degree_decimal + Decimal(1))
            ).exp()
            partial += summand
            summands[index] = float(summand)
        first = Decimal(terminal + 1)
        exponent = (-c * first * (first + Decimal(1))).exp()
        remainder = (
            Decimal(2 * (terminal + 1) + 1) + Decimal(1) / c
        ) * exponent
        arithmetic_scale = max(Decimal(1), partial, remainder)
        arithmetic_allowance = (
            Decimal(10) ** Decimal(-precision + 10)
        ) * arithmetic_scale
        upper = partial + remainder + arithmetic_allowance
        partial_float = float(partial)
        remainder_float = _upper_float(remainder)
        arithmetic_float = _upper_float(arithmetic_allowance)
        upper_float = _upper_float(upper)

    closed = bool(
        np.all(np.isfinite(summands))
        and np.all(summands > 0.0)
        and math.isfinite(partial_float)
        and partial_float > 0.0
        and math.isfinite(remainder_float)
        and remainder_float > 0.0
        and upper_float > partial_float
        and upper_float >= partial_float + remainder_float
    )
    return Chapter6HeatTraceBound(
        persistence_length=persistence,
        smoothing_time=smoothing,
        terminal_degree=terminal,
        decimal_precision=precision,
        summed_degrees=_readonly(degrees),
        summands=_readonly(summands),
        partial_sum=partial_float,
        remainder_bound=remainder_float,
        arithmetic_allowance=arithmetic_float,
        trace_upper_bound=upper_float,
        closed=closed,
        status=(
            "chapter6_heat_trace_bound_closed"
            if closed
            else "chapter6_heat_trace_bound_not_closed"
        ),
    )

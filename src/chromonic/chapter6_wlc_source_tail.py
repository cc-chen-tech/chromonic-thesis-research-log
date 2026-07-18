"""Projected-source tails and conditional transfer bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@dataclass(frozen=True)
class Chapter6AxisymmetricSourceTailBound:
    """Exact-plus-envelope tail of every stationary axisymmetric field."""

    maximum_degree: int
    next_even_degree: int
    summation_terminal_degree: int
    molecular_density: float
    angular_excluded_scale: float
    summed_degrees: np.ndarray
    onsager_eigenvalues: np.ndarray
    exact_linf_partial_sum: float
    envelope_linf_partial_sum: float
    linf_remainder_bound: float
    exact_l2_squared_partial_sum: float
    envelope_l2_squared_partial_sum: float
    l2_squared_remainder_bound: float
    first_omitted_coefficient_bound: float
    field_linf_tail_bound: float
    inverse_cube_linf_tail_bound: float
    field_l2_tail_bound: float
    inverse_cube_l2_tail_bound: float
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


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an even integer at least {minimum}")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def chapter6_axisymmetric_source_tail_bound(
    maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
    summation_terminal_degree: int = 2000,
) -> Chapter6AxisymmetricSourceTailBound:
    """Bound omitted stationary-field modes using positivity of the ODF."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    terminal = _even_degree(
        summation_terminal_degree,
        "summation_terminal_degree",
    )
    if terminal <= maximum:
        raise ValueError(
            "summation_terminal_degree must exceed maximum_degree"
        )
    density = _positive_real(molecular_density, "molecular_density")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    degrees = np.arange(maximum + 2, terminal + 1, 2, dtype=int)
    eigenvalues = np.asarray(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    degree_values = degrees.astype(float)
    weights = 2.0 * degree_values + 1.0
    magnitudes = -eigenvalues
    exact_linf_partial = float(np.sum(weights * magnitudes))
    envelope_linf_partial = float(np.sum(weights / degree_values**3))
    exact_l2_squared_partial = float(np.sum(weights * eigenvalues**2))
    envelope_l2_squared_partial = float(
        np.sum(weights / degree_values**6)
    )

    terminal_index = terminal // 2
    linf_remainder = float(
        1.0 / (2.0 * terminal_index)
        + 1.0 / (16.0 * terminal_index**2)
    )
    l2_squared_remainder = float(
        1.0 / (64.0 * terminal_index**4)
        + 1.0 / (320.0 * terminal_index**5)
    )
    prefactor = float(2.0 * excluded_scale * density)
    field_linf = float(prefactor * (exact_linf_partial + linf_remainder))
    envelope_linf = float(
        prefactor * (envelope_linf_partial + linf_remainder)
    )
    field_l2 = float(
        prefactor
        * math.sqrt(exact_l2_squared_partial + l2_squared_remainder)
    )
    envelope_l2 = float(
        prefactor
        * math.sqrt(envelope_l2_squared_partial + l2_squared_remainder)
    )
    next_degree = maximum + 2
    first_coefficient = float(
        prefactor
        * -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
        * math.sqrt(2.0 * next_degree + 1.0)
    )
    allowance = float(
        256.0
        * np.finfo(float).eps
        * max(
            1.0,
            exact_linf_partial,
            envelope_linf_partial,
            exact_l2_squared_partial,
            envelope_l2_squared_partial,
            field_linf,
            envelope_linf,
            field_l2,
            envelope_l2,
        )
    )
    diagnostics = (
        exact_linf_partial,
        envelope_linf_partial,
        linf_remainder,
        exact_l2_squared_partial,
        envelope_l2_squared_partial,
        l2_squared_remainder,
        first_coefficient,
        field_linf,
        envelope_linf,
        field_l2,
        envelope_l2,
    )
    closed = bool(
        len(degrees) > 0
        and np.all(eigenvalues < 0.0)
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and exact_linf_partial <= envelope_linf_partial + allowance
        and exact_l2_squared_partial
        <= envelope_l2_squared_partial + allowance
        and field_linf <= envelope_linf + allowance
        and field_l2 <= envelope_l2 + allowance
    )
    return Chapter6AxisymmetricSourceTailBound(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        summation_terminal_degree=terminal,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        summed_degrees=_readonly(degrees),
        onsager_eigenvalues=_readonly(eigenvalues),
        exact_linf_partial_sum=exact_linf_partial,
        envelope_linf_partial_sum=envelope_linf_partial,
        linf_remainder_bound=linf_remainder,
        exact_l2_squared_partial_sum=exact_l2_squared_partial,
        envelope_l2_squared_partial_sum=envelope_l2_squared_partial,
        l2_squared_remainder_bound=l2_squared_remainder,
        first_omitted_coefficient_bound=first_coefficient,
        field_linf_tail_bound=field_linf,
        inverse_cube_linf_tail_bound=envelope_linf,
        field_l2_tail_bound=field_l2,
        inverse_cube_l2_tail_bound=envelope_l2,
        closed=closed,
        status=(
            "chapter6_axisymmetric_source_tail_bound_closed"
            if closed
            else "chapter6_axisymmetric_source_tail_bound_not_closed"
        ),
    )

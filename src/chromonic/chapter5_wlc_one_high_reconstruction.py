"""Exact reconstruction of one-high/three-low four-mode response tensors."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import itertools
import math
from typing import Iterable


@dataclass(frozen=True)
class Chapter5WLCOneHighCubicDirectionDesign:
    dimension: int
    degree: int
    directions: tuple[tuple[int, ...], ...]
    exponents: tuple[tuple[int, ...], ...]
    design_matrix: tuple[tuple[int, ...], ...]
    inverse_matrix: tuple[tuple[Fraction, ...], ...]
    exact_rank: int
    exact_inverse_closed: bool


@dataclass(frozen=True)
class Chapter5WLCOneHighCubicCoefficientIntervals:
    direction_intervals: tuple[tuple[Fraction, Fraction], ...]
    coefficient_intervals: tuple[tuple[Fraction, Fraction], ...]
    direction_intervals_closed: bool
    coefficient_intervals_closed: bool


@dataclass(frozen=True)
class Chapter5WLCOneHighCubicUnitSphereBound:
    coefficient_absolute_upper_bounds: tuple[float, ...]
    monomial_sphere_factor_upper_bounds: tuple[float, ...]
    contribution_upper_bounds: tuple[float, ...]
    unit_sphere_absolute_upper_bound: float
    directed_rounding_closed: bool


@dataclass(frozen=True)
class Chapter5WLCOneHighCubicSectorFrobeniusBound:
    coefficient_absolute_upper_bounds: tuple[float, ...]
    tensor_entry_multiplicities: tuple[int, ...]
    low_cubic_frobenius_upper: float
    symmetric_high_slot_count: int
    symmetric_high_slot_factor: float
    one_high_sector_frobenius_upper: float
    directed_rounding_closed: bool


def _cubic_exponents() -> tuple[tuple[int, ...], ...]:
    exponents = []
    for first in range(4):
        for second in range(4 - first):
            for third in range(4 - first - second):
                fourth = 3 - first - second - third
                exponents.append((first, second, third, fourth))
    return tuple(exponents)


def _cubic_directions() -> tuple[tuple[int, ...], ...]:
    directions: list[tuple[int, ...]] = []
    for index in range(4):
        direction = [0] * 4
        direction[index] = 1
        directions.append(tuple(direction))
    for first, second in itertools.combinations(range(4), 2):
        for sign in (1, -1):
            direction = [0] * 4
            direction[first] = 1
            direction[second] = sign
            directions.append(tuple(direction))
    for indices in itertools.combinations(range(4), 3):
        direction = [0] * 4
        for index in indices:
            direction[index] = 1
        directions.append(tuple(direction))
    return tuple(directions)


def _design_matrix(
    directions: tuple[tuple[int, ...], ...],
    exponents: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            math.prod(component**power for component, power in zip(direction, exponent))
            for exponent in exponents
        )
        for direction in directions
    )


def _exact_inverse(
    matrix: tuple[tuple[int, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    size = len(matrix)
    augmented = [
        [Fraction(value) for value in row_values]
        + [Fraction(int(row_index == column)) for column in range(size)]
        for row_index, row_values in enumerate(matrix)
    ]
    if len(augmented) != size:
        raise RuntimeError("cubic direction design is not square")
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if augmented[row][column] != 0),
            None,
        )
        if pivot is None:
            raise RuntimeError("cubic direction design is singular")
        augmented[column], augmented[pivot] = (
            augmented[pivot],
            augmented[column],
        )
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            multiplier = augmented[row][column]
            if multiplier == 0:
                continue
            augmented[row] = [
                value - multiplier * pivot_entry
                for value, pivot_entry in zip(
                    augmented[row],
                    augmented[column],
                )
            ]
    return tuple(tuple(row[size:]) for row in augmented)


@lru_cache(maxsize=1)
def chapter5_wlc_one_high_cubic_direction_design() -> (
    Chapter5WLCOneHighCubicDirectionDesign
):
    exponents = _cubic_exponents()
    directions = _cubic_directions()
    matrix = _design_matrix(directions, exponents)
    inverse = _exact_inverse(matrix)
    return Chapter5WLCOneHighCubicDirectionDesign(
        dimension=4,
        degree=3,
        directions=directions,
        exponents=exponents,
        design_matrix=matrix,
        inverse_matrix=inverse,
        exact_rank=len(matrix),
        exact_inverse_closed=True,
    )


def reconstruct_chapter5_wlc_one_high_cubic_coefficients(
    direction_values: Iterable[Fraction],
) -> tuple[Fraction, ...]:
    values = tuple(Fraction(value) for value in direction_values)
    design = chapter5_wlc_one_high_cubic_direction_design()
    if len(values) != len(design.directions):
        raise ValueError("direction_values must contain exactly 20 values")
    return tuple(
        sum(inverse_entry * value for inverse_entry, value in zip(inverse_row, values))
        for inverse_row in design.inverse_matrix
    )


def reconstruct_chapter5_wlc_one_high_cubic_coefficient_intervals(
    direction_intervals: Iterable[tuple[Fraction, Fraction]],
) -> Chapter5WLCOneHighCubicCoefficientIntervals:
    intervals = tuple(
        (Fraction(lower), Fraction(upper)) for lower, upper in direction_intervals
    )
    design = chapter5_wlc_one_high_cubic_direction_design()
    if len(intervals) != len(design.directions):
        raise ValueError("direction_intervals must contain exactly 20 values")
    if any(lower > upper for lower, upper in intervals):
        raise ValueError("every lower endpoint must not exceed its upper endpoint")

    coefficient_intervals = []
    for inverse_row in design.inverse_matrix:
        lower_sum = Fraction(0)
        upper_sum = Fraction(0)
        for multiplier, (lower, upper) in zip(inverse_row, intervals):
            if multiplier >= 0:
                lower_sum += multiplier * lower
                upper_sum += multiplier * upper
            else:
                lower_sum += multiplier * upper
                upper_sum += multiplier * lower
        coefficient_intervals.append((lower_sum, upper_sum))
    return Chapter5WLCOneHighCubicCoefficientIntervals(
        direction_intervals=intervals,
        coefficient_intervals=tuple(coefficient_intervals),
        direction_intervals_closed=True,
        coefficient_intervals_closed=all(
            lower <= upper for lower, upper in coefficient_intervals
        ),
    )


def _decimal_fraction(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _upper_float(value: Decimal) -> float:
    if value == 0:
        return 0.0
    return math.nextafter(float(value), math.inf)


def bound_chapter5_wlc_one_high_cubic_unit_sphere(
    enclosure: Chapter5WLCOneHighCubicCoefficientIntervals,
) -> Chapter5WLCOneHighCubicUnitSphereBound:
    """Bound the one-high cubic polynomial on the low Euclidean unit sphere."""

    if not isinstance(
        enclosure,
        Chapter5WLCOneHighCubicCoefficientIntervals,
    ):
        raise TypeError("enclosure must be one-high cubic coefficient intervals")
    if not (
        enclosure.direction_intervals_closed and enclosure.coefficient_intervals_closed
    ):
        raise ValueError("coefficient intervals must be closed")
    design = chapter5_wlc_one_high_cubic_direction_design()
    if len(enclosure.coefficient_intervals) != len(design.exponents):
        raise ValueError("coefficient enclosure must contain exactly 20 values")

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        coefficients = []
        factors = []
        contributions = []
        total = Decimal(0)
        for (lower, upper), exponent in zip(
            enclosure.coefficient_intervals,
            design.exponents,
        ):
            coefficient = _decimal_fraction(max(abs(lower), abs(upper)))
            factor = Decimal(1)
            for power in exponent:
                if power == 0:
                    continue
                base = Decimal(power) / Decimal(3)
                factor *= base ** (power // 2)
                if power % 2:
                    factor *= base.sqrt()
            contribution = coefficient * factor
            coefficients.append(coefficient)
            factors.append(factor)
            contributions.append(contribution)
            total += contribution

    coefficient_values = tuple(_upper_float(value) for value in coefficients)
    factor_values = tuple(_upper_float(value) for value in factors)
    contribution_values = tuple(_upper_float(value) for value in contributions)
    total_value = _upper_float(total)
    closed = bool(
        math.isfinite(total_value)
        and total_value >= 0.0
        and all(
            math.isfinite(value) and value >= 0.0
            for values in (
                coefficient_values,
                factor_values,
                contribution_values,
            )
            for value in values
        )
    )
    return Chapter5WLCOneHighCubicUnitSphereBound(
        coefficient_absolute_upper_bounds=coefficient_values,
        monomial_sphere_factor_upper_bounds=factor_values,
        contribution_upper_bounds=contribution_values,
        unit_sphere_absolute_upper_bound=total_value,
        directed_rounding_closed=closed,
    )


def bound_chapter5_wlc_one_high_cubic_sector_frobenius(
    enclosure: Chapter5WLCOneHighCubicCoefficientIntervals,
) -> Chapter5WLCOneHighCubicSectorFrobeniusBound:
    """Bound the full symmetric one-high tensor in Frobenius norm.

    If ``c_alpha`` is the cubic monomial coefficient, the corresponding
    symmetric low-slot tensor entry is ``c_alpha / m_alpha``, where
    ``m_alpha=3!/prod(alpha_i!)``.  Summing over ordered low slots therefore
    contributes ``c_alpha^2/m_alpha``.  The distinguished high direction can
    occupy any of four symmetric fourth-order slots, adding a factor
    ``sqrt(4)=2`` to the sector Frobenius norm.
    """

    if not isinstance(
        enclosure,
        Chapter5WLCOneHighCubicCoefficientIntervals,
    ):
        raise TypeError("enclosure must be one-high cubic coefficient intervals")
    if not (
        enclosure.direction_intervals_closed and enclosure.coefficient_intervals_closed
    ):
        raise ValueError("coefficient intervals must be closed")
    design = chapter5_wlc_one_high_cubic_direction_design()
    if len(enclosure.coefficient_intervals) != len(design.exponents):
        raise ValueError("coefficient enclosure must contain exactly 20 values")

    coefficient_bounds = tuple(
        max(abs(lower), abs(upper)) for lower, upper in enclosure.coefficient_intervals
    )
    multiplicities = tuple(
        math.factorial(3) // math.prod(math.factorial(power) for power in exponent)
        for exponent in design.exponents
    )
    squared = sum(
        coefficient * coefficient / multiplicity
        for coefficient, multiplicity in zip(
            coefficient_bounds,
            multiplicities,
        )
    )
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        low_decimal = _decimal_fraction(squared).sqrt()
        sector_decimal = Decimal(2) * low_decimal
    low = _upper_float(low_decimal)
    sector = _upper_float(sector_decimal)
    coefficient_values = tuple(
        _upper_float(_decimal_fraction(value)) for value in coefficient_bounds
    )
    closed = bool(
        math.isfinite(low)
        and low >= 0.0
        and math.isfinite(sector)
        and Decimal.from_float(sector) >= Decimal(2) * low_decimal
        and all(math.isfinite(value) and value >= 0.0 for value in coefficient_values)
    )
    return Chapter5WLCOneHighCubicSectorFrobeniusBound(
        coefficient_absolute_upper_bounds=coefficient_values,
        tensor_entry_multiplicities=multiplicities,
        low_cubic_frobenius_upper=low,
        symmetric_high_slot_count=4,
        symmetric_high_slot_factor=2.0,
        one_high_sector_frobenius_upper=sector,
        directed_rounding_closed=closed,
    )

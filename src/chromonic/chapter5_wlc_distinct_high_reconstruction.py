"""Exact reconstruction of quartic sectors containing two distinct high modes."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import math
from typing import Iterable

from chromonic.chapter5_wlc_multihigh_reconstruction import (
    Chapter5WLCMultiHighCoefficientIntervals,
)
from chromonic.chapter5_wlc_one_high_reconstruction import (
    Chapter5WLCOneHighCubicCoefficientIntervals,
    chapter5_wlc_one_high_cubic_direction_design,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    Chapter5WLCQuarticCoefficientIntervals,
    chapter5_wlc_quartic_direction_design,
)


Interval = tuple[Fraction, Fraction]
Exponent = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class Chapter5WLCDistinctTwoHighDirectionDesign:
    dimension: int
    degree: int
    directions: tuple[Exponent, ...]
    exponents: tuple[Exponent, ...]
    design_matrix: tuple[tuple[int, ...], ...]
    inverse_matrix: tuple[tuple[Fraction, ...], ...]
    recovered_component_count: int
    known_single_high_component_count: int
    complete_symmetric_component_count: int
    exact_inverse_closed: bool


@dataclass(frozen=True)
class Chapter5WLCDistinctTwoHighCoefficientIntervals:
    direction_intervals: tuple[Interval, ...]
    coefficient_intervals: tuple[tuple[Exponent, Interval], ...]
    direction_intervals_closed: bool
    coefficient_intervals_closed: bool
    exact_first_single_high_tensor_consumed: bool
    exact_second_single_high_tensor_consumed: bool


@dataclass(frozen=True)
class Chapter5WLCDistinctTwoHighFrobeniusBound:
    tensor_frobenius_upper: float
    high_power_pair_frobenius_upper: dict[tuple[int, int], float]
    coefficient_absolute_upper_bounds: tuple[tuple[Exponent, float], ...]
    tensor_entry_multiplicities: tuple[tuple[Exponent, int], ...]
    directed_rounding_closed: bool


def _compositions(total: int, width: int) -> tuple[tuple[int, ...], ...]:
    if width == 1:
        return ((total,),)
    return tuple(
        (first, *tail)
        for first in range(total + 1)
        for tail in _compositions(total - first, width - 1)
    )


def _integer_design_matrix(
    directions: tuple[Exponent, ...],
    exponents: tuple[Exponent, ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            math.prod(
                coordinate**power
                for coordinate, power in zip(direction, exponent)
            )
            for exponent in exponents
        )
        for direction in directions
    )


def _exact_inverse(
    matrix: tuple[tuple[int, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    size = len(matrix)
    augmented = [
        [Fraction(value) for value in row]
        + [Fraction(int(row_index == column)) for column in range(size)]
        for row_index, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = next(
            (
                row
                for row in range(column, size)
                if augmented[row][column]
            ),
            None,
        )
        if pivot is None:
            raise RuntimeError("distinct-high direction design is singular")
        augmented[column], augmented[pivot] = (
            augmented[pivot],
            augmented[column],
        )
        pivot_value = augmented[column][column]
        augmented[column] = [
            value / pivot_value for value in augmented[column]
        ]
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
def chapter5_wlc_distinct_two_high_direction_design(
) -> Chapter5WLCDistinctTwoHighDirectionDesign:
    exponents = tuple(
        exponent
        for exponent in _compositions(4, 6)
        if exponent[4] > 0 and exponent[5] > 0
    )
    directions = exponents
    matrix = _integer_design_matrix(directions, exponents)
    inverse = _exact_inverse(matrix)
    exact_identity = all(
        sum(
            inverse[row][inner] * matrix[inner][column]
            for inner in range(len(matrix))
        )
        == int(row == column)
        for row in range(len(matrix))
        for column in range(len(matrix))
    )
    return Chapter5WLCDistinctTwoHighDirectionDesign(
        dimension=6,
        degree=4,
        directions=directions,
        exponents=exponents,
        design_matrix=matrix,
        inverse_matrix=inverse,
        recovered_component_count=len(exponents),
        known_single_high_component_count=105,
        complete_symmetric_component_count=126,
        exact_inverse_closed=bool(
            len(exponents) == 21
            and 105 + len(exponents) == 126
            and exact_identity
        ),
    )


def _interval(value: object) -> Interval:
    lower, upper = tuple(value)  # type: ignore[misc]
    result = Fraction(lower), Fraction(upper)
    if result[0] > result[1]:
        raise ValueError("every interval lower endpoint must not exceed its upper")
    return result


def _add(*values: Interval) -> Interval:
    return (
        sum((value[0] for value in values), Fraction(0)),
        sum((value[1] for value in values), Fraction(0)),
    )


def _scale(value: Interval, scalar: Fraction | int) -> Interval:
    factor = Fraction(scalar)
    if factor >= 0:
        return factor * value[0], factor * value[1]
    return factor * value[1], factor * value[0]


def _evaluate_interval_polynomial(
    coefficients: dict[Exponent, Interval],
    direction: Exponent,
) -> Interval:
    result = (Fraction(0), Fraction(0))
    for exponent, coefficient in coefficients.items():
        monomial = math.prod(
            Fraction(coordinate) ** power
            for coordinate, power in zip(direction, exponent)
        )
        result = _add(result, _scale(coefficient, monomial))
    return result


def _known_single_high_coefficients(
    low_enclosure: Chapter5WLCQuarticCoefficientIntervals,
    first_one_high: Chapter5WLCOneHighCubicCoefficientIntervals,
    first_multihigh: Chapter5WLCMultiHighCoefficientIntervals,
    second_one_high: Chapter5WLCOneHighCubicCoefficientIntervals,
    second_multihigh: Chapter5WLCMultiHighCoefficientIntervals,
) -> dict[Exponent, Interval]:
    low_design = chapter5_wlc_quartic_direction_design()
    one_design = chapter5_wlc_one_high_cubic_direction_design()
    low = dict(
        zip(
            low_design.exponents,
            (_interval(value) for value in low_enclosure.coefficient_intervals),
        )
    )
    first_one = dict(
        zip(
            one_design.exponents,
            (_interval(value) for value in first_one_high.coefficient_intervals),
        )
    )
    second_one = dict(
        zip(
            one_design.exponents,
            (_interval(value) for value in second_one_high.coefficient_intervals),
        )
    )
    canonical_multihigh = {
        (*low_exponent, high_power)
        for high_power in (2, 3, 4)
        for low_exponent in _compositions(4 - high_power, 4)
    }

    def validated_multihigh(
        value: Chapter5WLCMultiHighCoefficientIntervals,
    ) -> dict[tuple[int, ...], Interval]:
        entries = tuple(value.coefficient_intervals)
        keys = tuple(exponent for exponent, _ in entries)
        if (
            len(entries) != 15
            or len(set(keys)) != 15
            or set(keys) != canonical_multihigh
        ):
            raise ValueError(
                "multihigh inputs must cover the canonical exponent set"
            )
        return {
            exponent: _interval(interval) for exponent, interval in entries
        }

    first_multi = validated_multihigh(first_multihigh)
    second_multi = validated_multihigh(second_multihigh)
    if not (
        len(low) == 35
        and len(first_one) == 20
        and len(second_one) == 20
        and len(first_multi) == 15
        and len(second_multi) == 15
    ):
        raise ValueError("known coefficient enclosures have the wrong size")
    known: dict[Exponent, Interval] = {
        (*exponent, 0, 0): interval for exponent, interval in low.items()
    }
    known.update(
        {
            (*exponent, 1, 0): _scale(interval, 4)
            for exponent, interval in first_one.items()
        }
    )
    known.update(
        {
            (*exponent[:-1], exponent[-1], 0): interval
            for exponent, interval in first_multi.items()
        }
    )
    known.update(
        {
            (*exponent, 0, 1): _scale(interval, 4)
            for exponent, interval in second_one.items()
        }
    )
    known.update(
        {
            (*exponent[:-1], 0, exponent[-1]): interval
            for exponent, interval in second_multi.items()
        }
    )
    if len(known) != 105:
        raise RuntimeError("single-high inputs did not determine 105 components")
    return known


def reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
    low_enclosure: Chapter5WLCQuarticCoefficientIntervals,
    first_one_high: Chapter5WLCOneHighCubicCoefficientIntervals,
    first_multihigh: Chapter5WLCMultiHighCoefficientIntervals,
    second_one_high: Chapter5WLCOneHighCubicCoefficientIntervals,
    second_multihigh: Chapter5WLCMultiHighCoefficientIntervals,
    direction_intervals: Iterable[Interval],
) -> Chapter5WLCDistinctTwoHighCoefficientIntervals:
    """Recover all quartic coefficients containing both selected high modes."""

    if not isinstance(low_enclosure, Chapter5WLCQuarticCoefficientIntervals):
        raise TypeError("low_enclosure must be a quartic coefficient enclosure")
    if not all(
        isinstance(value, Chapter5WLCOneHighCubicCoefficientIntervals)
        for value in (first_one_high, second_one_high)
    ):
        raise TypeError("one-high inputs must be cubic coefficient enclosures")
    if not all(
        isinstance(value, Chapter5WLCMultiHighCoefficientIntervals)
        for value in (first_multihigh, second_multihigh)
    ):
        raise TypeError("multihigh inputs must be coefficient enclosures")
    if not (
        low_enclosure.direction_intervals_closed
        and low_enclosure.coefficient_intervals_closed
        and first_one_high.direction_intervals_closed
        and first_one_high.coefficient_intervals_closed
        and second_one_high.direction_intervals_closed
        and second_one_high.coefficient_intervals_closed
        and first_multihigh.direction_intervals_closed
        and first_multihigh.coefficient_intervals_closed
        and first_multihigh.exact_low_tensor_consumed
        and first_multihigh.exact_one_high_tensor_consumed
        and second_multihigh.direction_intervals_closed
        and second_multihigh.coefficient_intervals_closed
        and second_multihigh.exact_low_tensor_consumed
        and second_multihigh.exact_one_high_tensor_consumed
    ):
        raise ValueError("every known coefficient enclosure must close")
    design = chapter5_wlc_distinct_two_high_direction_design()
    intervals = tuple(_interval(value) for value in direction_intervals)
    if len(intervals) != len(design.directions):
        raise ValueError("direction_intervals must contain exactly 21 values")
    known = _known_single_high_coefficients(
        low_enclosure,
        first_one_high,
        first_multihigh,
        second_one_high,
        second_multihigh,
    )
    residuals = tuple(
        _add(
            interval,
            _scale(_evaluate_interval_polynomial(known, direction), -1),
        )
        for interval, direction in zip(intervals, design.directions)
    )
    recovered = []
    for exponent, inverse_row in zip(design.exponents, design.inverse_matrix):
        value = (Fraction(0), Fraction(0))
        for multiplier, residual in zip(inverse_row, residuals):
            value = _add(value, _scale(residual, multiplier))
        recovered.append((exponent, value))
    closed = bool(
        design.exact_inverse_closed
        and all(lower <= upper for _, (lower, upper) in recovered)
    )
    return Chapter5WLCDistinctTwoHighCoefficientIntervals(
        direction_intervals=intervals,
        coefficient_intervals=tuple(recovered),
        direction_intervals_closed=True,
        coefficient_intervals_closed=closed,
        exact_first_single_high_tensor_consumed=True,
        exact_second_single_high_tensor_consumed=True,
    )


def _decimal_fraction(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _upper_float(value: Decimal) -> float:
    if value == 0:
        return 0.0
    return math.nextafter(float(value), math.inf)


def bound_chapter5_wlc_distinct_two_high_frobenius(
    enclosure: Chapter5WLCDistinctTwoHighCoefficientIntervals,
) -> Chapter5WLCDistinctTwoHighFrobeniusBound:
    """Bound the full symmetric sector containing both selected high modes."""

    if not isinstance(
        enclosure,
        Chapter5WLCDistinctTwoHighCoefficientIntervals,
    ):
        raise TypeError("enclosure must be a distinct-high coefficient enclosure")
    design = chapter5_wlc_distinct_two_high_direction_design()
    entries = tuple(enclosure.coefficient_intervals)
    exponents = tuple(exponent for exponent, _ in entries)
    if not (
        enclosure.direction_intervals_closed
        and enclosure.coefficient_intervals_closed
        and enclosure.exact_first_single_high_tensor_consumed
        and enclosure.exact_second_single_high_tensor_consumed
        and len(enclosure.direction_intervals) == len(design.directions)
        and len(entries) == len(design.exponents)
        and len(set(exponents)) == len(design.exponents)
        and set(exponents) == set(design.exponents)
    ):
        raise ValueError(
            "distinct-high enclosure must carry complete exact provenance"
        )
    total = Fraction(0)
    pairs: dict[tuple[int, int], Fraction] = {}
    coefficients = []
    multiplicities = []
    for exponent, raw_interval in entries:
        lower, upper = _interval(raw_interval)
        coefficient = max(abs(lower), abs(upper))
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(power) for power in exponent
        )
        contribution = coefficient * coefficient / multiplicity
        total += contribution
        pair = exponent[-2], exponent[-1]
        pairs[pair] = pairs.get(pair, Fraction(0)) + contribution
        coefficients.append((exponent, coefficient))
        multiplicities.append((exponent, multiplicity))
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        total_upper = _upper_float(_decimal_fraction(total).sqrt())
        pair_upper = {
            pair: _upper_float(_decimal_fraction(value).sqrt())
            for pair, value in pairs.items()
        }
        coefficient_upper = tuple(
            (exponent, _upper_float(_decimal_fraction(value)))
            for exponent, value in coefficients
        )
    closed = bool(
        math.isfinite(total_upper)
        and total_upper >= 0.0
        and all(
            math.isfinite(value) and value >= 0.0
            for value in pair_upper.values()
        )
    )
    return Chapter5WLCDistinctTwoHighFrobeniusBound(
        tensor_frobenius_upper=total_upper,
        high_power_pair_frobenius_upper=pair_upper,
        coefficient_absolute_upper_bounds=coefficient_upper,
        tensor_entry_multiplicities=tuple(multiplicities),
        directed_rounding_closed=closed,
    )

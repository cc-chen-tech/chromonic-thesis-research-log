"""Exact 15-direction reconstruction of two-to-four-high WLC sectors.

The retained four-low quartic and one-high cubic tensors determine 55 of the
70 components of a symmetric fourth-order tensor on four low coordinates and
one selected high coordinate.  The remaining 15 components are recovered
from one pure-high ray, eight signed axis/high rays, and six pair/high rays.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import itertools
import math
from typing import Iterable

from chromonic.chapter5_wlc_one_high_reconstruction import (
    Chapter5WLCOneHighCubicCoefficientIntervals,
    chapter5_wlc_one_high_cubic_direction_design,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    Chapter5WLCQuarticCoefficientIntervals,
    chapter5_wlc_quartic_direction_design,
)


Interval = tuple[Fraction, Fraction]
Exponent = tuple[int, int, int, int, int]


@dataclass(frozen=True)
class Chapter5WLCMultiHighDirectionDesign:
    dimension: int
    degree: int
    directions: tuple[tuple[int, int, int, int, int], ...]
    recovered_component_count: int
    known_low_component_count: int
    known_one_high_component_count: int
    complete_symmetric_component_count: int
    exact_reduction_closed: bool


@dataclass(frozen=True)
class Chapter5WLCMultiHighCoefficientIntervals:
    direction_intervals: tuple[Interval, ...]
    coefficient_intervals: tuple[tuple[Exponent, Interval], ...]
    direction_intervals_closed: bool
    coefficient_intervals_closed: bool
    exact_low_tensor_consumed: bool
    exact_one_high_tensor_consumed: bool


@dataclass(frozen=True)
class Chapter5WLCMultiHighSectorFrobeniusBound:
    sector_frobenius_upper: dict[int, float]
    coefficient_absolute_upper_bounds: tuple[tuple[Exponent, float], ...]
    tensor_entry_multiplicities: tuple[tuple[Exponent, int], ...]
    directed_rounding_closed: bool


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


def _subtract(first: Interval, *rest: Interval) -> Interval:
    result = first
    for value in rest:
        result = _add(result, _scale(value, -1))
    return result


def _evaluate_interval_polynomial(
    coefficients: dict[tuple[int, ...], Interval],
    coordinates: tuple[int, int, int, int],
) -> Interval:
    result = (Fraction(0), Fraction(0))
    for exponent, coefficient in coefficients.items():
        monomial = math.prod(
            Fraction(coordinate) ** power
            for coordinate, power in zip(coordinates, exponent)
        )
        result = _add(result, _scale(coefficient, monomial))
    return result


def _multihigh_exponents() -> tuple[Exponent, ...]:
    exponents = []
    for high_power in (2, 3, 4):
        low_power = 4 - high_power
        for first in range(low_power + 1):
            for second in range(low_power - first + 1):
                for third in range(low_power - first - second + 1):
                    fourth = low_power - first - second - third
                    exponents.append((first, second, third, fourth, high_power))
    return tuple(exponents)


@lru_cache(maxsize=1)
def chapter5_wlc_multihigh_direction_design() -> Chapter5WLCMultiHighDirectionDesign:
    directions = [(0, 0, 0, 0, 1)]
    for axis in range(4):
        positive = [0] * 5
        negative = [0] * 5
        positive[axis] = 1
        negative[axis] = -1
        positive[4] = 1
        negative[4] = 1
        directions.extend((tuple(positive), tuple(negative)))
    for first, second in itertools.combinations(range(4), 2):
        direction = [0] * 5
        direction[first] = 1
        direction[second] = 1
        direction[4] = 1
        directions.append(tuple(direction))
    return Chapter5WLCMultiHighDirectionDesign(
        dimension=5,
        degree=4,
        directions=tuple(directions),  # type: ignore[arg-type]
        recovered_component_count=15,
        known_low_component_count=35,
        known_one_high_component_count=20,
        complete_symmetric_component_count=70,
        exact_reduction_closed=bool(
            len(directions) == 15 and 35 + 20 + len(directions) == 70
        ),
    )


def reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
    low_enclosure: Chapter5WLCQuarticCoefficientIntervals,
    one_high_enclosure: Chapter5WLCOneHighCubicCoefficientIntervals,
    direction_intervals: Iterable[Interval],
) -> Chapter5WLCMultiHighCoefficientIntervals:
    """Recover every component containing two, three, or four high slots.

    The one-high input represents ``T(h,x,x,x)``.  Its contribution to the
    full diagonal quartic ``T(x+h)^4`` is therefore four times that cubic.
    """

    if not isinstance(low_enclosure, Chapter5WLCQuarticCoefficientIntervals):
        raise TypeError("low_enclosure must be a quartic coefficient enclosure")
    if not isinstance(
        one_high_enclosure,
        Chapter5WLCOneHighCubicCoefficientIntervals,
    ):
        raise TypeError(
            "one_high_enclosure must be a one-high cubic coefficient enclosure"
        )
    if not (
        low_enclosure.coefficient_intervals_closed
        and one_high_enclosure.coefficient_intervals_closed
    ):
        raise ValueError("known low and one-high coefficient intervals must close")
    intervals = tuple(_interval(value) for value in direction_intervals)
    design = chapter5_wlc_multihigh_direction_design()
    if len(intervals) != len(design.directions):
        raise ValueError("direction_intervals must contain exactly 15 values")

    low_design = chapter5_wlc_quartic_direction_design()
    one_high_design = chapter5_wlc_one_high_cubic_direction_design()
    low = dict(zip(low_design.exponents, low_enclosure.coefficient_intervals))
    one_high = dict(
        zip(
            one_high_design.exponents,
            one_high_enclosure.coefficient_intervals,
        )
    )
    if len(low) != 35 or len(one_high) != 20:
        raise ValueError("known coefficient enclosures have the wrong size")

    recovered: dict[Exponent, Interval] = {}
    pure_high = intervals[0]
    recovered[(0, 0, 0, 0, 4)] = pure_high
    quadratic_diagonal = []
    cubic_linear = []
    for axis in range(4):
        positive = intervals[1 + 2 * axis]
        negative = intervals[2 + 2 * axis]
        low_exponent = tuple(4 if index == axis else 0 for index in range(4))
        one_high_exponent = tuple(3 if index == axis else 0 for index in range(4))
        quadratic = _scale(
            _subtract(
                _add(positive, negative),
                _scale(low[low_exponent], 2),
                _scale(pure_high, 2),
            ),
            Fraction(1, 2),
        )
        cubic = _scale(
            _subtract(
                positive,
                negative,
                _scale(one_high[one_high_exponent], 8),
            ),
            Fraction(1, 2),
        )
        quadratic_diagonal.append(quadratic)
        cubic_linear.append(cubic)
        exponent2 = [0] * 5
        exponent2[axis] = 2
        exponent2[4] = 2
        recovered[tuple(exponent2)] = quadratic  # type: ignore[index]
        exponent3 = [0] * 5
        exponent3[axis] = 1
        exponent3[4] = 3
        recovered[tuple(exponent3)] = cubic  # type: ignore[index]

    pair_offset = 9
    for pair_index, (first, second) in enumerate(itertools.combinations(range(4), 2)):
        low_coordinates = tuple(int(index in (first, second)) for index in range(4))
        pair_value = intervals[pair_offset + pair_index]
        low_value = _evaluate_interval_polynomial(low, low_coordinates)
        one_high_value = _evaluate_interval_polynomial(
            one_high,
            low_coordinates,
        )
        cross = _subtract(
            pair_value,
            low_value,
            _scale(one_high_value, 4),
            pure_high,
            quadratic_diagonal[first],
            quadratic_diagonal[second],
            cubic_linear[first],
            cubic_linear[second],
        )
        exponent = [0] * 5
        exponent[first] = 1
        exponent[second] = 1
        exponent[4] = 2
        recovered[tuple(exponent)] = cross  # type: ignore[index]

    exponents = _multihigh_exponents()
    if set(recovered) != set(exponents):
        raise RuntimeError("15-direction reduction did not recover every component")
    ordered = tuple((exponent, recovered[exponent]) for exponent in exponents)
    closed = bool(
        design.exact_reduction_closed
        and all(lower <= upper for _, (lower, upper) in ordered)
    )
    return Chapter5WLCMultiHighCoefficientIntervals(
        direction_intervals=intervals,
        coefficient_intervals=ordered,
        direction_intervals_closed=True,
        coefficient_intervals_closed=closed,
        exact_low_tensor_consumed=True,
        exact_one_high_tensor_consumed=True,
    )


def _decimal_fraction(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def _upper_float(value: Decimal) -> float:
    if value == 0:
        return 0.0
    return math.nextafter(float(value), math.inf)


def bound_chapter5_wlc_multihigh_sector_frobenius(
    enclosure: Chapter5WLCMultiHighCoefficientIntervals,
) -> Chapter5WLCMultiHighSectorFrobeniusBound:
    """Bound each full symmetric multihigh sector in Frobenius norm."""

    if not isinstance(enclosure, Chapter5WLCMultiHighCoefficientIntervals):
        raise TypeError("enclosure must be a multihigh coefficient enclosure")
    if not enclosure.coefficient_intervals_closed:
        raise ValueError("multihigh coefficient intervals must be closed")

    coefficients = []
    multiplicities = []
    squared = {2: Fraction(0), 3: Fraction(0), 4: Fraction(0)}
    for exponent, (lower, upper) in enclosure.coefficient_intervals:
        coefficient = max(abs(lower), abs(upper))
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(power) for power in exponent
        )
        coefficients.append((exponent, coefficient))
        multiplicities.append((exponent, multiplicity))
        squared[exponent[-1]] += coefficient * coefficient / multiplicity

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        sector = {
            high_power: _upper_float(_decimal_fraction(value).sqrt())
            for high_power, value in squared.items()
        }
        coefficient_values = tuple(
            (exponent, _upper_float(_decimal_fraction(value)))
            for exponent, value in coefficients
        )
    closed = bool(
        all(math.isfinite(value) and value >= 0.0 for value in sector.values())
        and all(
            math.isfinite(value) and value >= 0.0 for _, value in coefficient_values
        )
    )
    return Chapter5WLCMultiHighSectorFrobeniusBound(
        sector_frobenius_upper=sector,
        coefficient_absolute_upper_bounds=coefficient_values,
        tensor_entry_multiplicities=tuple(multiplicities),
        directed_rounding_closed=closed,
    )

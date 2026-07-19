"""Exact direction design for a four-mode homogeneous quartic response."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import itertools
from typing import Iterable


@dataclass(frozen=True)
class Chapter5WLCQuarticDirectionDesign:
    dimension: int
    degree: int
    directions: tuple[tuple[int, ...], ...]
    exponents: tuple[tuple[int, ...], ...]
    design_matrix: tuple[tuple[int, ...], ...]
    inverse_matrix: tuple[tuple[Fraction, ...], ...]
    exact_rank: int
    exact_inverse_closed: bool


@dataclass(frozen=True)
class Chapter5WLCQuarticCoefficientIntervals:
    direction_intervals: tuple[tuple[Fraction, Fraction], ...]
    coefficient_intervals: tuple[tuple[Fraction, Fraction], ...]
    direction_intervals_closed: bool
    coefficient_intervals_closed: bool


def _quartic_exponents() -> tuple[tuple[int, ...], ...]:
    exponents = []
    for first in range(5):
        for second in range(5 - first):
            for third in range(5 - first - second):
                fourth = 4 - first - second - third
                exponents.append((first, second, third, fourth))
    return tuple(exponents)


def _quartic_directions() -> tuple[tuple[int, ...], ...]:
    directions: list[tuple[int, ...]] = []
    for index in range(4):
        direction = [0] * 4
        direction[index] = 1
        directions.append(tuple(direction))
    for first, second in itertools.combinations(range(4), 2):
        for first_value, second_value in ((1, 1), (1, -1), (2, 1)):
            direction = [0] * 4
            direction[first] = first_value
            direction[second] = second_value
            directions.append(tuple(direction))
    for first, second, third in itertools.combinations(range(4), 3):
        for signs in ((1, 1, 1), (1, 1, -1), (1, -1, 1)):
            direction = [0] * 4
            for index, sign in zip((first, second, third), signs):
                direction[index] = sign
            directions.append(tuple(direction))
    directions.append((1, 1, 1, 1))
    return tuple(directions)


def _integer_design_matrix(
    directions: tuple[tuple[int, ...], ...],
    exponents: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            int(
                direction[0] ** exponent[0]
                * direction[1] ** exponent[1]
                * direction[2] ** exponent[2]
                * direction[3] ** exponent[3]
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
                if augmented[row][column] != 0
            ),
            None,
        )
        if pivot is None:
            raise RuntimeError("quartic direction design is singular")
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
    return tuple(
        tuple(row[size:])
        for row in augmented
    )


@lru_cache(maxsize=1)
def chapter5_wlc_quartic_direction_design(
) -> Chapter5WLCQuarticDirectionDesign:
    exponents = _quartic_exponents()
    directions = _quartic_directions()
    matrix = _integer_design_matrix(directions, exponents)
    inverse = _exact_inverse(matrix)
    return Chapter5WLCQuarticDirectionDesign(
        dimension=4,
        degree=4,
        directions=directions,
        exponents=exponents,
        design_matrix=matrix,
        inverse_matrix=inverse,
        exact_rank=len(matrix),
        exact_inverse_closed=True,
    )


def reconstruct_chapter5_wlc_quartic_coefficients(
    direction_values: Iterable[Fraction],
) -> tuple[Fraction, ...]:
    """Recover monomial coefficients from all 35 exact direction values."""

    values = tuple(Fraction(value) for value in direction_values)
    design = chapter5_wlc_quartic_direction_design()
    if len(values) != len(design.directions):
        raise ValueError("direction_values must contain exactly 35 values")
    return tuple(
        sum(
            inverse_entry * value
            for inverse_entry, value in zip(inverse_row, values)
        )
        for inverse_row in design.inverse_matrix
    )


def reconstruct_chapter5_wlc_quartic_coefficient_intervals(
    direction_intervals: Iterable[tuple[Fraction, Fraction]],
) -> Chapter5WLCQuarticCoefficientIntervals:
    """Propagate 35 direction intervals through the exact rational inverse."""

    intervals = tuple(
        (Fraction(lower), Fraction(upper))
        for lower, upper in direction_intervals
    )
    design = chapter5_wlc_quartic_direction_design()
    if len(intervals) != len(design.directions):
        raise ValueError("direction_intervals must contain exactly 35 values")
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
    closed = bool(
        all(lower <= upper for lower, upper in coefficient_intervals)
    )
    return Chapter5WLCQuarticCoefficientIntervals(
        direction_intervals=intervals,
        coefficient_intervals=tuple(coefficient_intervals),
        direction_intervals_closed=True,
        coefficient_intervals_closed=closed,
    )

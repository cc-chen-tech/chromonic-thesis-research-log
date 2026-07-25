"""Exact ten-ray reconstruction of the Chapter 5 retained-low Hessian."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
from typing import Iterable


Interval = tuple[Fraction, Fraction]
IntervalMatrix = tuple[tuple[Interval, ...], ...]


@dataclass(frozen=True)
class Chapter5WLCSymmetricHessianDirectionDesign:
    dimension: int
    directions: tuple[tuple[int, ...], ...]
    diagonal_direction_count: int
    pair_direction_count: int
    exact_reconstruction_closed: bool


@dataclass(frozen=True)
class Chapter5WLCSymmetricHessianIntervals:
    direction_intervals: tuple[Interval, ...]
    matrix_intervals: IntervalMatrix
    direction_intervals_closed: bool
    symmetric_matrix_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_intervals_closed
            and self.symmetric_matrix_closed
            and self.status == "chapter5_wlc_symmetric_hessian_intervals_closed"
        )


@dataclass(frozen=True)
class Chapter5WLCSymmetricHessianOperatorBound:
    dimension: int
    absolute_row_sum_uppers: tuple[float, ...]
    operator_norm_upper: float
    interval_matrix_closed: bool
    strict_contraction: bool
    directed_rounding_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.interval_matrix_closed
            and self.directed_rounding_closed
            and math.isfinite(self.operator_norm_upper)
            and self.status == "chapter5_wlc_symmetric_hessian_operator_bound_closed"
        )


def chapter5_wlc_symmetric_hessian_direction_design() -> (
    Chapter5WLCSymmetricHessianDirectionDesign
):
    """Return axes followed by the six pair sums in four dimensions."""

    directions = []
    for axis in range(4):
        direction = [0] * 4
        direction[axis] = 1
        directions.append(tuple(direction))
    for first, second in itertools.combinations(range(4), 2):
        direction = [0] * 4
        direction[first] = 1
        direction[second] = 1
        directions.append(tuple(direction))
    return Chapter5WLCSymmetricHessianDirectionDesign(
        dimension=4,
        directions=tuple(directions),
        diagonal_direction_count=4,
        pair_direction_count=6,
        exact_reconstruction_closed=len(directions) == 10,
    )


def _validated_intervals(values: Iterable[Interval]) -> tuple[Interval, ...]:
    intervals = tuple((Fraction(lower), Fraction(upper)) for lower, upper in values)
    if len(intervals) != 10:
        raise ValueError("direction_intervals must contain exactly 10 values")
    if any(lower > upper for lower, upper in intervals):
        raise ValueError("every lower endpoint must not exceed its upper endpoint")
    return intervals


def _subtract(left: Interval, right: Interval) -> Interval:
    return left[0] - right[1], left[1] - right[0]


def reconstruct_chapter5_wlc_symmetric_hessian_intervals(
    direction_intervals: Iterable[Interval],
) -> Chapter5WLCSymmetricHessianIntervals:
    """Reconstruct ``H`` from ``Q(e_i)`` and ``Q(e_i+e_j)`` exactly."""

    intervals = _validated_intervals(direction_intervals)
    matrix: list[list[Interval | None]] = [[None for _ in range(4)] for _ in range(4)]
    for axis in range(4):
        matrix[axis][axis] = intervals[axis]
    for index, (first, second) in enumerate(
        itertools.combinations(range(4), 2),
        start=4,
    ):
        cross = _subtract(
            _subtract(intervals[index], intervals[first]),
            intervals[second],
        )
        cross = cross[0] / 2, cross[1] / 2
        matrix[first][second] = cross
        matrix[second][first] = cross
    completed: IntervalMatrix = tuple(
        tuple(value for value in row if value is not None) for row in matrix
    )
    symmetric = bool(
        all(
            completed[row][column] == completed[column][row]
            for row in range(4)
            for column in range(4)
        )
    )
    closed = bool(len(completed) == 4 and symmetric)
    return Chapter5WLCSymmetricHessianIntervals(
        direction_intervals=intervals,
        matrix_intervals=completed,
        direction_intervals_closed=True,
        symmetric_matrix_closed=symmetric,
        status=(
            "chapter5_wlc_symmetric_hessian_intervals_closed"
            if closed
            else "chapter5_wlc_symmetric_hessian_intervals_open"
        ),
    )


def _validated_matrix(values: object) -> IntervalMatrix:
    try:
        rows = tuple(tuple(row) for row in values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("matrix_intervals must be a four-by-four sequence") from error
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise ValueError("matrix_intervals must be a four-by-four sequence")
    matrix = tuple(
        tuple((Fraction(lower), Fraction(upper)) for lower, upper in row)
        for row in rows
    )
    if any(lower > upper for row in matrix for lower, upper in row):
        raise ValueError("every lower endpoint must not exceed its upper endpoint")
    if any(
        matrix[row][column] != matrix[column][row]
        for row in range(4)
        for column in range(4)
    ):
        raise ValueError("matrix_intervals must be exactly symmetric")
    return matrix


def bound_chapter5_wlc_symmetric_hessian_operator_norm(
    matrix_intervals: object,
) -> Chapter5WLCSymmetricHessianOperatorBound:
    """Bound every point matrix by its exact interval absolute row sums."""

    matrix = _validated_matrix(matrix_intervals)
    exact_rows = tuple(
        sum(max(abs(lower), abs(upper)) for lower, upper in matrix[row])
        for row in range(4)
    )
    row_uppers = tuple(math.nextafter(float(value), math.inf) for value in exact_rows)
    upper = math.nextafter(max(row_uppers), math.inf)
    directed = bool(
        math.isfinite(upper)
        and all(
            Fraction.from_float(row_upper) >= exact
            for row_upper, exact in zip(row_uppers, exact_rows)
        )
    )
    return Chapter5WLCSymmetricHessianOperatorBound(
        dimension=4,
        absolute_row_sum_uppers=row_uppers,
        operator_norm_upper=upper,
        interval_matrix_closed=True,
        strict_contraction=bool(directed and upper < 1.0),
        directed_rounding_closed=directed,
        status=(
            "chapter5_wlc_symmetric_hessian_operator_bound_closed"
            if directed
            else "chapter5_wlc_symmetric_hessian_operator_bound_open"
        ),
    )

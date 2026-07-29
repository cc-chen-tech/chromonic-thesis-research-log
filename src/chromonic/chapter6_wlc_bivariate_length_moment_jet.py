"""Arb-enclosed bivariate jets for exact all-length chain moments."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_length_moment_jet import (
    evaluate_chapter6_arb_length_moment_jet,
)


@dataclass(frozen=True)
class Chapter6ArbBivariateLengthMomentJet:
    """Coefficients of ``sum_(n>=1) n^k exp(n B(t,u))``."""

    maximum_total_order: int
    maximum_length_moment: int
    matrix_dimension: int
    lifted_dimension: int
    output_row: int
    output_column: int
    precision_bits: int
    monomials: tuple[tuple[int, int], ...]
    length_moment_coefficient_balls: tuple[tuple[Any, ...], ...]
    exact_infinite_length_sum_certified: bool
    status: str

    def coefficient_ball(
        self,
        moment_order: int,
        first_order: int,
        second_order: int,
    ) -> Any:
        if (
            isinstance(moment_order, bool)
            or not isinstance(moment_order, Integral)
            or not 0 <= int(moment_order) <= self.maximum_length_moment
        ):
            raise ValueError("moment_order is outside the retained range")
        monomial = (int(first_order), int(second_order))
        try:
            index = self.monomials.index(monomial)
        except ValueError as error:
            raise ValueError(
                "the requested monomial is outside the retained triangle"
            ) from error
        return self.length_moment_coefficient_balls[int(moment_order)][index]

    @property
    def closed(self) -> bool:
        monomial_count = (
            (self.maximum_total_order + 1)
            * (self.maximum_total_order + 2)
            // 2
        )
        return bool(
            1 <= self.maximum_total_order <= 4
            and 1 <= self.maximum_length_moment <= 5
            and self.matrix_dimension > 0
            and self.lifted_dimension
            == monomial_count * self.matrix_dimension
            and len(self.monomials) == monomial_count
            and len(self.length_moment_coefficient_balls)
            == self.maximum_length_moment + 1
            and all(
                len(coefficients) == monomial_count
                and all(value.is_finite() for value in coefficients)
                for coefficients in self.length_moment_coefficient_balls
            )
            and self.exact_infinite_length_sum_certified
            and self.status
            == "chapter6_arb_bivariate_length_moment_jet_closed"
        )


def _triangular_monomials(order: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (first, total - first)
        for total in range(order + 1)
        for first in range(total, -1, -1)
    )


def _validated_order(value: object, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if not 1 <= result <= maximum:
        raise ValueError(f"{name} must be from one through {maximum}")
    return result


def evaluate_chapter6_arb_bivariate_length_moment_jet(
    *,
    generator_coefficient_blocks: object,
    activity_ball: Any,
    maximum_total_order: int = 4,
    maximum_length_moment: int = 5,
    output_row: int = 0,
    output_column: int = 0,
    precision_bits: int = 128,
) -> Chapter6ArbBivariateLengthMomentJet:
    """Evaluate a triangular bivariate generator jet without a length cutoff.

    Each total-degree coefficient is reconstructed from rigorous univariate
    slices ``u=z*t``. This keeps high-order coefficient magnitudes out of the
    lower-order Arb matrix-exponential recursions and avoids block-lift
    wrapping while preserving noncommutative matrix ordering.
    """

    order = _validated_order(
        maximum_total_order,
        "maximum_total_order",
        4,
    )
    maximum_moment = _validated_order(
        maximum_length_moment,
        "maximum_length_moment",
        5,
    )
    if not isinstance(generator_coefficient_blocks, dict):
        raise TypeError("generator_coefficient_blocks must be a dictionary")
    arb, arb_mat, ctx = _load_flint()
    blocks: dict[tuple[int, int], Any] = {}
    dimension = None
    for raw_key, block in generator_coefficient_blocks.items():
        if (
            not isinstance(raw_key, tuple)
            or len(raw_key) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, Integral)
                for value in raw_key
            )
        ):
            raise TypeError("generator coefficient keys must be integer pairs")
        key = (int(raw_key[0]), int(raw_key[1]))
        if key[0] < 0 or key[1] < 0 or sum(key) > order:
            raise ValueError(
                "generator coefficient key is outside the retained triangle"
            )
        if not isinstance(block, arb_mat):
            raise TypeError("generator coefficients must be Arb matrices")
        if dimension is None:
            dimension = block.nrows()
        if (
            block.nrows() != dimension
            or block.ncols() != dimension
            or any(
                not block[row, column].is_finite()
                for row in range(dimension)
                for column in range(dimension)
            )
        ):
            raise ValueError(
                "generator coefficients must be finite square matrices "
                "with one shape"
            )
        blocks[key] = block
    if (0, 0) not in blocks or dimension is None or dimension <= 0:
        raise ValueError("generator coefficients must contain a nonempty base")
    for value, name in (
        (output_row, "output_row"),
        (output_column, "output_column"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or not 0 <= int(value) < dimension
        ):
            raise ValueError(f"{name} must select one matrix index")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or int(precision_bits) < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    if not isinstance(activity_ball, arb) or not activity_ball.is_finite():
        raise ValueError("activity_ball must be a finite Arb scalar")

    monomials = _triangular_monomials(order)
    lifted_dimension = len(monomials) * dimension
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        interpolation_points = {
            0: (0,),
            1: (0, 1),
            2: (-1, 0, 1),
            3: (-1, 0, 1, 2),
            4: (-2, -1, 0, 1, 2),
        }
        slice_points = tuple(
            sorted(
                {
                    point
                    for points in interpolation_points.values()
                    for point in points
                }
            )
        )
        slices = {}
        for point in slice_points:
            univariate_blocks = []
            for total_order in range(order + 1):
                combined = arb_mat(dimension, dimension)
                for first_order in range(total_order, -1, -1):
                    second_order = total_order - first_order
                    block = blocks.get((first_order, second_order))
                    if block is not None:
                        combined += block * arb(point**second_order)
                univariate_blocks.append(combined)
            slices[point] = evaluate_chapter6_arb_length_moment_jet(
                generator_coefficient_blocks=tuple(univariate_blocks),
                activity_ball=activity_ball,
                maximum_length_moment=maximum_moment,
                output_row=int(output_row),
                output_column=int(output_column),
                precision_bits=int(precision_bits),
            )

        moment_lists = [[] for _ in range(maximum_moment + 1)]
        for total_order in range(order + 1):
            points = interpolation_points[total_order]
            vandermonde = arb_mat(len(points), len(points))
            for row, point in enumerate(points):
                for second_order in range(len(points)):
                    vandermonde[row, second_order] = arb(
                        point**second_order
                    )
            inverse = vandermonde.inv()
            for moment_order in range(maximum_moment + 1):
                values = arb_mat(len(points), 1)
                for row, point in enumerate(points):
                    values[row, 0] = slices[point].length_moment_coefficient_balls[
                        moment_order
                    ][total_order]
                coefficients = inverse * values
                moment_lists[moment_order].extend(
                    coefficients[second_order, 0]
                    for second_order in range(len(points))
                )
        moments = tuple(tuple(values) for values in moment_lists)
        finite = bool(
            all(slice_jet.closed for slice_jet in slices.values())
            and all(
                value.is_finite()
                for coefficients in moments
                for value in coefficients
            )
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbBivariateLengthMomentJet(
        maximum_total_order=order,
        maximum_length_moment=maximum_moment,
        matrix_dimension=dimension,
        lifted_dimension=lifted_dimension,
        output_row=int(output_row),
        output_column=int(output_column),
        precision_bits=int(precision_bits),
        monomials=monomials,
        length_moment_coefficient_balls=tuple(moments),
        exact_infinite_length_sum_certified=finite,
        status=(
            "chapter6_arb_bivariate_length_moment_jet_closed"
            if finite
            else "chapter6_arb_bivariate_length_moment_jet_open"
        ),
    )

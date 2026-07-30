"""Sparse Arb jet algebra for one ordered pair of high insertions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    _validated_arb_coefficient_blocks,
)


@dataclass(frozen=True)
class Chapter6ArbSparseOrderedAggregateSeries:
    """All-length ordered aggregate series through low order two."""

    order: int
    block_size: int
    precision_bits: int
    scaling_steps: int
    taylor_degree: int
    scaled_generator_norm_upper: float
    scaled_exponential_tail_upper: float
    aggregate_series: tuple[Any, Any, Any]
    sparse_exponential_enclosed: bool
    sparse_resolvent_enclosed: bool
    infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order == 2
            and self.block_size > 0
            and self.precision_bits >= 64
            and self.scaling_steps >= 0
            and self.taylor_degree > 0
            and self.scaled_generator_norm_upper >= 0.0
            and self.scaled_exponential_tail_upper >= 0.0
            and self.sparse_exponential_enclosed
            and self.sparse_resolvent_enclosed
            and not self.infinite_length_sum_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_sparse_ordered_aggregate_series_closed"
        )


def _keys() -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (first, second, order)
        for first in range(3)
        for second in range(first, 3)
        for order in range(3)
    )


def _zero_components(size: int, arb_mat: Any) -> dict[tuple[int, int, int], Any]:
    return {key: arb_mat(size, size) for key in _keys()}


def _identity_components(
    size: int,
    arb: Any,
    arb_mat: Any,
) -> dict[tuple[int, int, int], Any]:
    result = _zero_components(size, arb_mat)
    for stage in range(3):
        for index in range(size):
            result[stage, stage, 0][index, index] = arb(1)
    return result


def _component_product(
    left: dict[tuple[int, int, int], Any],
    right: dict[tuple[int, int, int], Any],
    *,
    size: int,
    arb_mat: Any,
) -> dict[tuple[int, int, int], Any]:
    result = _zero_components(size, arb_mat)
    for first in range(3):
        for second in range(first, 3):
            for order in range(3):
                for middle in range(first, second + 1):
                    for left_order in range(order + 1):
                        result[first, second, order] += (
                            left[first, middle, left_order]
                            * right[
                                middle,
                                second,
                                order - left_order,
                            ]
                        )
    return result


def _component_sum_in_place(
    target: dict[tuple[int, int, int], Any],
    source: dict[tuple[int, int, int], Any],
) -> None:
    for key in _keys():
        target[key] += source[key]


def _component_scale_in_place(
    components: dict[tuple[int, int, int], Any],
    scalar: Any,
) -> None:
    for key in _keys():
        components[key] *= scalar


def _virtual_row_sum_norm_upper(
    components: dict[tuple[int, int, int], Any],
    *,
    size: int,
    arb: Any,
) -> float:
    largest = arb(0)
    for first in range(3):
        for low_row in range(3):
            for row in range(size):
                total = arb(0)
                for second in range(first, 3):
                    for low_column in range(low_row, 3):
                        block = components[
                            first,
                            second,
                            low_column - low_row,
                        ]
                        for column in range(size):
                            total += abs(block[row, column])
                largest = largest.max(total.upper())
    return math.nextafter(float(largest.upper()), math.inf)


def _finite_components(
    components: dict[tuple[int, int, int], Any],
    *,
    size: int,
) -> bool:
    return bool(
        all(
            components[key][row, column].is_finite()
            for key in _keys()
            for row in range(size)
            for column in range(size)
        )
    )


def _high_product(
    left: dict[tuple[int, int], Any],
    right: dict[tuple[int, int], Any],
    *,
    size: int,
    arb_mat: Any,
) -> dict[tuple[int, int], Any]:
    result = {
        (first, second): arb_mat(size, size)
        for first in range(3)
        for second in range(first, 3)
    }
    for first in range(3):
        for second in range(first, 3):
            for middle in range(first, second + 1):
                result[first, second] += (
                    left[first, middle] * right[middle, second]
                )
    return result


def _base_high_resolvent(
    transfer: dict[tuple[int, int], Any],
    *,
    size: int,
    arb: Any,
    arb_mat: Any,
) -> dict[tuple[int, int], Any]:
    identity = arb_mat(size, size)
    for index in range(size):
        identity[index, index] = arb(1)
    result: dict[tuple[int, int], Any] = {}
    for stage in range(3):
        result[stage, stage] = (
            identity - transfer[stage, stage]
        ).inv()
    for span in range(1, 3):
        for first in range(3 - span):
            second = first + span
            forcing = arb_mat(size, size)
            for middle in range(first + 1, second + 1):
                forcing = forcing + (
                    transfer[first, middle] * result[middle, second]
                )
            result[first, second] = result[first, first] * forcing
    return result


def evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series(
    *,
    common_generator_coefficient_blocks: object,
    first_direction_ball: object,
    second_direction_ball: object,
    precision_bits: int = 128,
    output_row: int = 0,
    output_column: int = 0,
) -> Chapter6ArbSparseOrderedAggregateSeries:
    """Evaluate one ordered all-length response without dense lifted blocks."""

    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    arb, arb_mat, ctx = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        common_generator_coefficient_blocks,
        arb_mat,
    )
    if len(blocks) != 3:
        raise ValueError(
            "common_generator_coefficient_blocks must contain three orders"
        )
    size = blocks[0].nrows()
    for value, name in (
        (output_row, "output_row"),
        (output_column, "output_column"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < size
        ):
            raise ValueError(f"{name} must index the coefficient matrix")
    for direction, name in (
        (first_direction_ball, "first_direction_ball"),
        (second_direction_ball, "second_direction_ball"),
    ):
        if (
            not isinstance(direction, arb_mat)
            or direction.nrows() != size
            or direction.ncols() != size
        ):
            raise ValueError(f"{name} must match the common generator")

    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        generator = _zero_components(size, arb_mat)
        for stage in range(3):
            for order, block in enumerate(blocks):
                generator[stage, stage, order] = block
        generator[0, 1, 0] = first_direction_ball
        generator[1, 2, 0] = second_direction_ball

        norm_upper = _virtual_row_sum_norm_upper(
            generator,
            size=size,
            arb=arb,
        )
        scaling_steps = max(
            0,
            math.ceil(math.log2(norm_upper / 0.25))
            if norm_upper > 0.25
            else 0,
        )
        scale = arb(1) / (2**scaling_steps)
        scaled = {
            key: generator[key] * scale
            for key in _keys()
        }
        scaled_norm = math.nextafter(
            norm_upper / (2**scaling_steps),
            math.inf,
        )
        tail_target = math.ldexp(
            1.0,
            -(precision_bits + scaling_steps + 64),
        )
        degree = 0
        tail = math.exp(scaled_norm) * scaled_norm
        while tail > tail_target:
            degree += 1
            tail *= scaled_norm / (degree + 1)
            if degree > 256:
                raise RuntimeError("sparse exponential Taylor degree exhausted")

        result = _identity_components(size, arb, arb_mat)
        term = _identity_components(size, arb, arb_mat)
        for order in range(1, degree + 1):
            term = _component_product(
                term,
                scaled,
                size=size,
                arb_mat=arb_mat,
            )
            _component_scale_in_place(term, arb(1) / order)
            _component_sum_in_place(result, term)
        tail_ball = arb(0, repr(tail))
        for key in _keys():
            for row in range(size):
                for column in range(size):
                    result[key][row, column] += tail_ball
        for _ in range(scaling_steps):
            result = _component_product(
                result,
                result,
                size=size,
                arb_mat=arb_mat,
            )
        exponential_closed = _finite_components(result, size=size)

        transfer_by_order = tuple(
            {
                (first, second): result[first, second, order]
                for first in range(3)
                for second in range(first, 3)
            }
            for order in range(3)
        )
        resolvent = [
            _base_high_resolvent(
                transfer_by_order[0],
                size=size,
                arb=arb,
                arb_mat=arb_mat,
            )
        ]
        for order in range(1, 3):
            forcing = {
                (first, second): arb_mat(size, size)
                for first in range(3)
                for second in range(first, 3)
            }
            for transfer_order in range(1, order + 1):
                product = _high_product(
                    transfer_by_order[transfer_order],
                    resolvent[order - transfer_order],
                    size=size,
                    arb_mat=arb_mat,
                )
                for key, value in product.items():
                    forcing[key] += value
            resolvent.append(
                _high_product(
                    resolvent[0],
                    forcing,
                    size=size,
                    arb_mat=arb_mat,
                )
            )
        aggregate = tuple(
            coefficient[0, 2][output_row, output_column]
            for coefficient in resolvent
        )
        resolvent_closed = bool(
            all(value.is_finite() for value in aggregate)
            and all(
                value.is_finite()
                for coefficient in resolvent
                for matrix in coefficient.values()
                for row in range(size)
                for column in range(size)
                for value in (matrix[row, column],)
            )
        )
    finally:
        ctx.prec = previous

    enclosed = bool(exponential_closed and resolvent_closed)
    return Chapter6ArbSparseOrderedAggregateSeries(
        order=2,
        block_size=size,
        precision_bits=precision_bits,
        scaling_steps=scaling_steps,
        taylor_degree=degree,
        scaled_generator_norm_upper=scaled_norm,
        scaled_exponential_tail_upper=tail,
        aggregate_series=aggregate,
        sparse_exponential_enclosed=exponential_closed,
        sparse_resolvent_enclosed=resolvent_closed,
        infinite_length_sum_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_sparse_ordered_aggregate_series_closed"
            if enclosed
            else "chapter6_arb_sparse_ordered_aggregate_series_open"
        ),
    )

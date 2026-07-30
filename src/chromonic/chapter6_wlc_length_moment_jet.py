"""Arb Taylor jets for exact all-length raw chain moments."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    evaluate_chapter6_arb_matrix_exponential_jet_balls,
)


_MOMENT_POWER_COEFFICIENTS = (
    (0, 1),
    (0, -1, 1),
    (0, 1, -3, 2),
    (0, -1, 7, -12, 6),
    (0, 1, -15, 50, -60, 24),
    (0, -1, 31, -180, 390, -360, 120),
)


@dataclass(frozen=True)
class Chapter6ArbLengthMomentJet:
    """Coefficient balls for ``sum_(n>=1) n^k exp(nB(t))``."""

    taylor_order: int
    maximum_length_moment: int
    matrix_dimension: int
    output_row: int
    output_column: int
    precision_bits: int
    length_moment_coefficient_balls: tuple[tuple[Any, ...], ...]
    matrix_exponential_jet_enclosed: bool
    exact_infinite_length_sum_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            1 <= self.taylor_order <= 4
            and 1 <= self.maximum_length_moment <= 5
            and self.matrix_dimension > 0
            and 0 <= self.output_row < self.matrix_dimension
            and 0 <= self.output_column < self.matrix_dimension
            and self.precision_bits >= 64
            and len(self.length_moment_coefficient_balls)
            == self.maximum_length_moment + 1
            and all(
                len(coefficients) == self.taylor_order + 1
                and all(value.is_finite() for value in coefficients)
                for coefficients in self.length_moment_coefficient_balls
            )
            and self.matrix_exponential_jet_enclosed
            and self.exact_infinite_length_sum_certified
            and self.status == "chapter6_arb_length_moment_jet_closed"
        )


def _identity_matrix(size: int, arb: Any, arb_mat: Any) -> Any:
    identity = arb_mat(size, size)
    for index in range(size):
        identity[index, index] = arb(1)
    return identity


def _matrix_series_product(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
    arb_mat: Any,
) -> tuple[Any, ...]:
    order = min(len(left), len(right)) - 1
    size = left[0].nrows()
    result = []
    for coefficient_order in range(order + 1):
        coefficient = arb_mat(size, size)
        for left_order in range(coefficient_order + 1):
            coefficient += (
                left[left_order]
                * right[coefficient_order - left_order]
            )
        result.append(coefficient)
    return tuple(result)


def _resolvent_series(
    transfer: tuple[Any, ...],
    arb: Any,
    arb_mat: Any,
) -> tuple[Any, ...]:
    size = transfer[0].nrows()
    identity = _identity_matrix(size, arb, arb_mat)
    base = (identity - transfer[0]).inv()
    result = [base]
    for coefficient_order in range(1, len(transfer)):
        forcing = arb_mat(size, size)
        for transfer_order in range(1, coefficient_order + 1):
            forcing += (
                transfer[transfer_order]
                * result[coefficient_order - transfer_order]
            )
        result.append(base * forcing)
    return tuple(result)


def evaluate_chapter6_arb_length_moment_jet(
    *,
    generator_coefficient_blocks: object,
    activity_ball: Any,
    maximum_length_moment: int = 5,
    output_row: int = 0,
    output_column: int = 0,
    precision_bits: int = 128,
) -> Chapter6ArbLengthMomentJet:
    """Evaluate raw chain moments through one finite Taylor order.

    If ``R=(I-exp(B))^-1``, the first moments are polynomials in ``R``:
    ``L0=R-I``, ``L1=R^2-R``, and so on through ``L5``. This removes the
    chain-length cutoff exactly while retaining Arb coefficient correlations.
    """

    if (
        isinstance(maximum_length_moment, bool)
        or not isinstance(maximum_length_moment, Integral)
        or not 1 <= int(maximum_length_moment) <= 5
    ):
        raise ValueError("maximum_length_moment must be from one through five")
    maximum = int(maximum_length_moment)
    if isinstance(generator_coefficient_blocks, (str, bytes)):
        raise TypeError("generator_coefficient_blocks must be a sequence")
    try:
        blocks = tuple(generator_coefficient_blocks)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "generator_coefficient_blocks must be a sequence"
        ) from error
    if not 2 <= len(blocks) <= 5:
        raise ValueError(
            "generator_coefficient_blocks must contain orders zero through "
            "one, two, three, or four"
        )
    dimension = blocks[0].nrows()
    if any(
        block.nrows() != dimension or block.ncols() != dimension
        for block in blocks
    ):
        raise ValueError("every generator coefficient block must be square")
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
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    if not activity_ball.is_finite():
        raise ValueError("activity_ball must be finite")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            blocks,
            contour_length_ball=arb(1),
            precision_bits=precision_bits,
        )
        resolvent = _resolvent_series(
            exponential.coefficient_blocks,
            arb,
            arb_mat,
        )
        powers = [None, resolvent]
        for _ in range(2, maximum + 2):
            powers.append(
                _matrix_series_product(powers[-1], resolvent, arb_mat)
            )
        identity = _identity_matrix(dimension, arb, arb_mat)
        moments = []
        for moment_order in range(maximum + 1):
            power_coefficients = _MOMENT_POWER_COEFFICIENTS[moment_order]
            coefficients = []
            for coefficient_order in range(len(blocks)):
                coefficient = arb_mat(dimension, dimension)
                for power, scalar in enumerate(power_coefficients):
                    if power > 0 and scalar:
                        coefficient += scalar * powers[power][
                            coefficient_order
                        ]
                if moment_order == 0 and coefficient_order == 0:
                    coefficient -= identity
                coefficients.append(
                    activity_ball
                    * coefficient[int(output_row), int(output_column)]
                )
            moments.append(tuple(coefficients))
        entries_finite = bool(
            exponential.closed
            and all(
                value.is_finite()
                for coefficients in moments
                for value in coefficients
            )
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbLengthMomentJet(
        taylor_order=len(blocks) - 1,
        maximum_length_moment=maximum,
        matrix_dimension=dimension,
        output_row=int(output_row),
        output_column=int(output_column),
        precision_bits=int(precision_bits),
        length_moment_coefficient_balls=tuple(moments),
        matrix_exponential_jet_enclosed=exponential.closed,
        exact_infinite_length_sum_certified=entries_finite,
        status=(
            "chapter6_arb_length_moment_jet_closed"
            if entries_finite
            else "chapter6_arb_length_moment_jet_open"
        ),
    )

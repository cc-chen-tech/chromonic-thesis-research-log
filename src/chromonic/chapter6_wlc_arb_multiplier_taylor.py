"""Exact low-order multiplier Taylor polynomials on the P246 subspace."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
from numbers import Integral
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_TENSOR_DIRECTIONS,
    Chapter6SymmetricFourthFrame,
)


def chapter6_homogeneous_multi_indices(
    order: int,
    dimension: int,
) -> tuple[tuple[int, ...], ...]:
    """Return all nonnegative multi-indices of one total homogeneous order."""

    if (
        isinstance(order, bool)
        or not isinstance(order, Integral)
        or int(order) < 1
        or int(order) > 4
    ):
        raise ValueError("order must be an integer from one through four")
    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, Integral)
        or int(dimension) < 1
        or int(dimension) > 6
    ):
        raise ValueError("dimension must be an integer from one through six")

    def compositions(total: int, width: int) -> tuple[tuple[int, ...], ...]:
        if width == 1:
            return ((total,),)
        return tuple(
            (first, *tail)
            for first in range(total + 1)
            for tail in compositions(total - first, width - 1)
        )

    return compositions(int(order), int(dimension))


def chapter6_p246_multi_indices(order: int) -> tuple[tuple[int, int, int], ...]:
    """Return deterministic three-variable multi-indices of one total order."""

    if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= 4:
        raise ValueError("order must be an integer from one through four")
    return tuple(
        (a, b, order - a - b)
        for a in range(order + 1)
        for b in range(order + 1 - a)
    )


def _fraction_rank(matrix: Sequence[Sequence[Fraction]]) -> int:
    rows = [list(row) for row in matrix]
    if not rows:
        return 0
    row_count = len(rows)
    column_count = len(rows[0])
    pivot_row = 0
    for column in range(column_count):
        pivot = next(
            (row for row in range(pivot_row, row_count) if rows[row][column]),
            None,
        )
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        value = rows[pivot_row][column]
        rows[pivot_row] = [entry / value for entry in rows[pivot_row]]
        for row in range(row_count):
            if row == pivot_row:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(rows[row], rows[pivot_row])
                ]
        pivot_row += 1
        if pivot_row == row_count:
            break
    return pivot_row


def _fraction_inverse(
    matrix: Sequence[Sequence[Fraction]],
) -> tuple[tuple[Fraction, ...], ...]:
    size = len(matrix)
    rows = [
        [*row, *(Fraction(index == column) for column in range(size))]
        for index, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = next(row for row in range(column, size) if rows[row][column])
        rows[column], rows[pivot] = rows[pivot], rows[column]
        value = rows[column][column]
        rows[column] = [entry / value for entry in rows[column]]
        for row in range(size):
            if row == column:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(rows[row], rows[column])
                ]
    return tuple(tuple(row[size:]) for row in rows)


def _exact_frame(order: int):
    indices = chapter6_p246_multi_indices(order)
    selected_rows = []
    selected_indices = []
    for direction_index, direction in enumerate(CHAPTER6_P246_TENSOR_DIRECTIONS):
        row = tuple(
            Fraction(
                math.prod(
                    entry**power for entry, power in zip(direction, alpha)
                )
            )
            for alpha in indices
        )
        candidate = [*selected_rows, row]
        if _fraction_rank(candidate) > len(selected_rows):
            selected_rows.append(row)
            selected_indices.append(direction_index)
        if len(selected_rows) == len(indices):
            break
    if len(selected_rows) != len(indices):
        raise RuntimeError("declared P246 directions do not span the polynomial")
    return indices, tuple(selected_indices), _fraction_inverse(selected_rows)


CHAPTER6_P246_POLYNOMIAL_FRAMES = MappingProxyType(
    {order: _exact_frame(order) for order in range(1, 5)}
)


def _arb_integer_power(value: Any, exponent: int, arb: Any) -> Any:
    """Evaluate a small nonnegative power without Flint's crossing-zero bug."""

    result = arb(1)
    for _ in range(exponent):
        result *= value
    return result


@dataclass(frozen=True)
class Chapter6ArbHomogeneousPolynomial:
    """Arb enclosure of one homogeneous polynomial in three variables."""

    order: int
    multi_indices: tuple[tuple[int, int, int], ...]
    selected_direction_indices: tuple[int, ...]
    coefficient_balls: Mapping[tuple[int, int, int], Any]
    exact_frame_certified: bool
    homogeneous_polynomial_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_frame_certified
            and self.homogeneous_polynomial_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and self.status == "chapter6_arb_homogeneous_polynomial_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbMultiplierTaylor:
    """Complete source multiplier Taylor polynomial through order four."""

    homogeneous_polynomials: tuple[Chapter6ArbHomogeneousPolynomial, ...]
    every_order_enclosed: bool
    multiplier_taylor_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            len(self.homogeneous_polynomials) == 4
            and self.every_order_enclosed
            and self.multiplier_taylor_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and self.status == "chapter6_arb_multiplier_taylor_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbHomogeneousPolynomialND:
    """Arb enclosure of one homogeneous polynomial in finite dimension."""

    dimension: int
    order: int
    multi_indices: tuple[tuple[int, ...], ...]
    selected_direction_indices: tuple[int, ...]
    coefficient_balls: Mapping[tuple[int, ...], Any]
    exact_frame_certified: bool
    homogeneous_polynomial_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_frame_certified
            and self.homogeneous_polynomial_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and self.status
            == "chapter6_arb_homogeneous_polynomial_nd_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbMultiplierTaylorND:
    """Complete multiplier Taylor polynomial in one finite modal frame."""

    dimension: int
    frame: Chapter6SymmetricFourthFrame
    homogeneous_polynomials: tuple[Chapter6ArbHomogeneousPolynomialND, ...]
    every_order_enclosed: bool
    multiplier_taylor_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            len(self.homogeneous_polynomials) == 4
            and self.every_order_enclosed
            and self.multiplier_taylor_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and self.status == "chapter6_arb_multiplier_taylor_nd_enclosed"
        )


def _nd_polynomial_frame(
    order: int,
    frame: Chapter6SymmetricFourthFrame,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[tuple[Fraction, ...], ...],
]:
    indices = chapter6_homogeneous_multi_indices(order, frame.dimension)
    selected_rows = []
    selected_indices = []
    rank = 0
    for direction_index, direction in enumerate(frame.directions):
        row = tuple(
            Fraction(math.prod(
                entry**power
                for entry, power in zip(direction, alpha)
            ))
            for alpha in indices
        )
        candidate_rank = _fraction_rank((*selected_rows, row))
        if candidate_rank > rank:
            selected_rows.append(row)
            selected_indices.append(direction_index)
            rank = candidate_rank
            if rank == len(indices):
                break
    if rank != len(indices):
        raise RuntimeError("fourth frame does not span a lower-order polynomial")
    return (
        indices,
        tuple(selected_indices),
        _fraction_inverse(selected_rows),
    )


def evaluate_chapter6_arb_homogeneous_polynomial_nd(
    order: int,
    directional_coefficient_balls: Sequence[Any],
    frame: Chapter6SymmetricFourthFrame,
) -> Chapter6ArbHomogeneousPolynomialND:
    """Reconstruct one normalized-ray polynomial in the supplied exact frame."""

    if not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame must be a Chapter6SymmetricFourthFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    values = tuple(directional_coefficient_balls)
    if len(values) != frame.component_count:
        raise ValueError("directional coefficients must match the exact frame")
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in values
    ):
        raise ValueError("every directional coefficient must be a finite Arb ball")
    indices, selected, inverse = _nd_polynomial_frame(order, frame)
    arb, _, _ = _load_flint()
    homogeneous = []
    for direction_index in selected:
        direction = frame.directions[direction_index]
        norm = arb(sum(entry * entry for entry in direction)).sqrt()
        homogeneous.append(
            values[direction_index] * _arb_integer_power(norm, order, arb)
        )
    coefficients = {}
    for alpha, inverse_row in zip(indices, inverse):
        value = arb(0)
        for rational, directional in zip(inverse_row, homogeneous):
            if rational:
                value += (
                    arb(rational.numerator)
                    / arb(rational.denominator)
                    * directional
                )
        coefficients[alpha] = value
    enclosed = bool(all(value.is_finite() for value in coefficients.values()))
    return Chapter6ArbHomogeneousPolynomialND(
        dimension=frame.dimension,
        order=int(order),
        multi_indices=indices,
        selected_direction_indices=selected,
        coefficient_balls=MappingProxyType(coefficients),
        exact_frame_certified=frame.exact_frame_certified,
        homogeneous_polynomial_enclosed=enclosed,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status=(
            "chapter6_arb_homogeneous_polynomial_nd_enclosed"
            if enclosed
            else "chapter6_arb_homogeneous_polynomial_nd_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_directional_taylor_frobenius_upper(
    directional_coefficient_balls_by_order: object,
    frame: Chapter6SymmetricFourthFrame,
) -> tuple[float, float, float, float]:
    """Reconstruct Taylor tensors and return outward Frobenius bounds.

    The order-``k`` homogeneous Taylor polynomial is
    ``sum_alpha c_alpha x^alpha = D^k f[x^k] / k!``.  Consequently its
    symmetric derivative tensor obeys

    ``||D^k f||_F^2 = sum_alpha k! alpha! |c_alpha|^2``.
    """

    if not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame must be a Chapter6SymmetricFourthFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        directional_by_order = tuple(directional_coefficient_balls_by_order)
    except TypeError as error:
        raise TypeError(
            "directional_coefficient_balls_by_order must be a sequence"
        ) from error
    if len(directional_by_order) != 4:
        raise ValueError(
            "directional_coefficient_balls_by_order must contain four orders"
        )

    arb, _, _ = _load_flint()
    bounds = []
    for order, directional in enumerate(directional_by_order, start=1):
        polynomial = evaluate_chapter6_arb_homogeneous_polynomial_nd(
            order,
            tuple(directional),
            frame,
        )
        squared = arb(0)
        for alpha, coefficient in polynomial.coefficient_balls.items():
            alpha_factorial = math.prod(
                math.factorial(entry) for entry in alpha
            )
            coefficient_upper = arb(abs(coefficient).upper())
            squared += (
                math.factorial(order)
                * alpha_factorial
                * coefficient_upper**2
            )
        bounds.append(
            math.nextafter(float(squared.sqrt().upper()), math.inf)
        )
    return tuple(bounds)  # type: ignore[return-value]


def evaluate_chapter6_arb_multiplier_taylor_nd(
    directional_jets: Sequence[Any],
    frame: Chapter6SymmetricFourthFrame,
) -> Chapter6ArbMultiplierTaylorND:
    """Reconstruct a complete dimension-independent multiplier Taylor model."""

    if not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame must be a Chapter6SymmetricFourthFrame")
    jets = tuple(directional_jets)
    if len(jets) != frame.component_count:
        raise ValueError("directional jets must match the exact frame")
    if any(not getattr(jet, "closed", False) for jet in jets):
        raise ValueError("every directional jet must be closed")
    return evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
        tuple(
            tuple(
                jet.multiplier_coefficient_balls[order]
                for jet in jets
            )
            for order in range(1, 5)
        ),
        frame,
    )


def evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
    directional_coefficient_balls_by_order: Sequence[Sequence[Any]],
    frame: Chapter6SymmetricFourthFrame,
) -> Chapter6ArbMultiplierTaylorND:
    """Reconstruct a multiplier Taylor model from replayable ray intervals.

    This is the serialization boundary used by long-running rigorous
    direction sweeps.  It consumes the same normalized ray coefficients as
    :func:`evaluate_chapter6_arb_multiplier_taylor_nd`, but does not require
    the original in-memory fixed-mass jet objects.
    """

    if not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame must be a Chapter6SymmetricFourthFrame")
    directional_by_order = tuple(
        tuple(values) for values in directional_coefficient_balls_by_order
    )
    if len(directional_by_order) != 4:
        raise ValueError(
            "directional coefficient balls must contain four orders"
        )
    if any(
        len(values) != frame.component_count
        for values in directional_by_order
    ):
        raise ValueError(
            "every directional coefficient order must match the exact frame"
        )
    polynomials = tuple(
        evaluate_chapter6_arb_homogeneous_polynomial_nd(
            order,
            directional_by_order[order - 1],
            frame,
        )
        for order in range(1, 5)
    )
    every_order = bool(all(polynomial.closed for polynomial in polynomials))
    return Chapter6ArbMultiplierTaylorND(
        dimension=frame.dimension,
        frame=frame,
        homogeneous_polynomials=polynomials,
        every_order_enclosed=every_order,
        multiplier_taylor_enclosed=every_order,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status=(
            "chapter6_arb_multiplier_taylor_nd_enclosed"
            if every_order
            else "chapter6_arb_multiplier_taylor_nd_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_polynomial_direction_expansion_nd(
    polynomial: Chapter6ArbHomogeneousPolynomialND,
    base_coordinates: Sequence[Any],
    direction_coordinates: Sequence[Any],
) -> tuple[Any, ...]:
    """Expand one finite-dimensional homogeneous polynomial along a line."""

    if not isinstance(polynomial, Chapter6ArbHomogeneousPolynomialND):
        raise TypeError("polynomial has the wrong type")
    if not polynomial.closed:
        raise ValueError("polynomial must be closed")
    base = tuple(base_coordinates)
    direction = tuple(direction_coordinates)
    if len(base) != polynomial.dimension or len(direction) != polynomial.dimension:
        raise ValueError("base and direction dimensions must match the polynomial")
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in (*base, *direction)
    ):
        raise ValueError("base and direction coordinates must be finite Arb balls")
    arb, _, _ = _load_flint()
    expansion = [arb(0) for _ in range(polynomial.order + 1)]
    for alpha, coefficient in polynomial.coefficient_balls.items():
        ranges = tuple(range(power + 1) for power in alpha)
        for beta in itertools.product(*ranges):
            power = sum(beta)
            term = arb(coefficient)
            for axis in range(polynomial.dimension):
                term *= math.comb(alpha[axis], beta[axis])
                base_power = alpha[axis] - beta[axis]
                if base_power:
                    term *= _arb_integer_power(
                        base[axis],
                        base_power,
                        arb,
                    )
                if beta[axis]:
                    term *= _arb_integer_power(
                        direction[axis],
                        beta[axis],
                        arb,
                    )
            expansion[power] += term
    return tuple(expansion)


def evaluate_chapter6_arb_multiplier_taylor_direction_expansion_nd(
    taylor: Chapter6ArbMultiplierTaylorND,
    base_coordinates: Sequence[Any],
    direction_coordinates: Sequence[Any],
) -> tuple[Any, ...]:
    """Expand a complete finite-dimensional multiplier predictor."""

    if not isinstance(taylor, Chapter6ArbMultiplierTaylorND):
        raise TypeError("taylor has the wrong type")
    if not taylor.closed:
        raise ValueError("taylor must be closed")
    arb, _, _ = _load_flint()
    total = [arb(0) for _ in range(5)]
    for polynomial in taylor.homogeneous_polynomials:
        expansion = evaluate_chapter6_arb_polynomial_direction_expansion_nd(
            polynomial,
            base_coordinates,
            direction_coordinates,
        )
        for order, coefficient in enumerate(expansion):
            total[order] += coefficient
    return tuple(total)


def evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion_nd(
    taylor: Chapter6ArbMultiplierTaylorND,
    affine_slopes: Sequence[float],
    base_coordinates: Sequence[Any],
    direction_coordinates: Sequence[Any],
) -> tuple[Any, ...]:
    """Expand the ND Taylor predictor after exact affine cancellation."""

    if not isinstance(taylor, Chapter6ArbMultiplierTaylorND):
        raise TypeError("taylor has the wrong type")
    if not taylor.closed:
        raise ValueError("taylor must be closed")
    slopes = tuple(float(value) for value in affine_slopes)
    base = tuple(base_coordinates)
    direction = tuple(direction_coordinates)
    if (
        len(slopes) != taylor.dimension
        or len(base) != taylor.dimension
        or len(direction) != taylor.dimension
        or any(not math.isfinite(value) for value in slopes)
    ):
        raise ValueError("affine data must match the Taylor dimension")
    arb, _, _ = _load_flint()
    total = [arb(0) for _ in range(5)]
    linear = taylor.homogeneous_polynomials[0]
    for alpha, coefficient in linear.coefficient_balls.items():
        axis = alpha.index(1)
        residual = coefficient - chapter6_enclose_binary64(slopes[axis])
        total[0] += residual * base[axis]
        total[1] += residual * direction[axis]
    for polynomial in taylor.homogeneous_polynomials[1:]:
        expansion = evaluate_chapter6_arb_polynomial_direction_expansion_nd(
            polynomial,
            base,
            direction,
        )
        for order, coefficient in enumerate(expansion):
            total[order] += coefficient
    return tuple(total)


def evaluate_chapter6_arb_homogeneous_polynomial(
    order: int,
    directional_coefficient_balls: Sequence[Any],
) -> Chapter6ArbHomogeneousPolynomial:
    """Reconstruct one Taylor-coefficient polynomial from normalized rays."""

    indices = chapter6_p246_multi_indices(order)
    values = tuple(directional_coefficient_balls)
    if len(values) != 15:
        raise ValueError("exactly 15 directional coefficient balls are required")
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in values
    ):
        raise ValueError("every directional coefficient must be a finite Arb ball")
    _, selected, inverse = CHAPTER6_P246_POLYNOMIAL_FRAMES[order]
    arb, _, _ = _load_flint()
    homogeneous = []
    for direction_index in selected:
        direction = CHAPTER6_P246_TENSOR_DIRECTIONS[direction_index]
        norm = arb(sum(entry * entry for entry in direction)).sqrt()
        homogeneous.append(
            values[direction_index] * _arb_integer_power(norm, order, arb)
        )
    coefficients = {}
    for alpha, inverse_row in zip(indices, inverse):
        value = arb(0)
        for rational, directional in zip(inverse_row, homogeneous):
            if rational:
                value += (
                    arb(rational.numerator)
                    / arb(rational.denominator)
                    * directional
                )
        coefficients[alpha] = value
    return Chapter6ArbHomogeneousPolynomial(
        order=order,
        multi_indices=indices,
        selected_direction_indices=selected,
        coefficient_balls=MappingProxyType(coefficients),
        exact_frame_certified=True,
        homogeneous_polynomial_enclosed=True,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status="chapter6_arb_homogeneous_polynomial_enclosed",
    )


def evaluate_chapter6_arb_multiplier_taylor(
    directional_jets: Sequence[Any],
) -> Chapter6ArbMultiplierTaylor:
    """Reconstruct source multiplier polynomials from 15 closed jets."""

    jets = tuple(directional_jets)
    if len(jets) != 15:
        raise ValueError("exactly 15 directional jets are required")
    if any(not getattr(jet, "closed", False) for jet in jets):
        raise ValueError("every directional jet must be closed")
    polynomials = tuple(
        evaluate_chapter6_arb_homogeneous_polynomial(
            order,
            tuple(jet.multiplier_coefficient_balls[order] for jet in jets),
        )
        for order in range(1, 5)
    )
    every_order = bool(all(polynomial.closed for polynomial in polynomials))
    return Chapter6ArbMultiplierTaylor(
        homogeneous_polynomials=polynomials,
        every_order_enclosed=every_order,
        multiplier_taylor_enclosed=every_order,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status=(
            "chapter6_arb_multiplier_taylor_enclosed"
            if every_order
            else "chapter6_arb_multiplier_taylor_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_multiplier_taylor_direction_expansion(
    taylor: Chapter6ArbMultiplierTaylor,
    base_coordinates: Sequence[Any],
    direction_coordinates: Sequence[Any],
) -> tuple[Any, ...]:
    """Expand the complete degree-four predictor along one affine line."""

    if not isinstance(taylor, Chapter6ArbMultiplierTaylor):
        raise TypeError("taylor has the wrong type")
    if not taylor.closed:
        raise ValueError("taylor must be closed")
    arb, _, _ = _load_flint()
    total = [arb(0) for _ in range(5)]
    for polynomial in taylor.homogeneous_polynomials:
        expansion = evaluate_chapter6_arb_polynomial_direction_expansion(
            polynomial,
            base_coordinates,
            direction_coordinates,
        )
        for order, coefficient in enumerate(expansion):
            total[order] += coefficient
    return tuple(total)


def evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion(
    taylor: Chapter6ArbMultiplierTaylor,
    affine_slopes: Sequence[float],
    base_coordinates: Sequence[Any],
    direction_coordinates: Sequence[Any],
) -> tuple[Any, ...]:
    """Expand ``p(x+t*u)-s dot (x+t*u)`` without interval cancellation."""

    if not isinstance(taylor, Chapter6ArbMultiplierTaylor):
        raise TypeError("taylor has the wrong type")
    if not taylor.closed:
        raise ValueError("taylor must be closed")
    slopes = tuple(float(value) for value in affine_slopes)
    if len(slopes) != 3 or any(not math.isfinite(value) for value in slopes):
        raise ValueError("affine_slopes must contain three finite values")
    base = tuple(base_coordinates)
    direction = tuple(direction_coordinates)
    if len(base) != 3 or len(direction) != 3:
        raise ValueError("base and direction must have three coordinates")
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in (*base, *direction)
    ):
        raise ValueError("base and direction coordinates must be finite Arb balls")

    arb, _, _ = _load_flint()
    total = [arb(0) for _ in range(5)]
    linear = taylor.homogeneous_polynomials[0]
    for alpha, coefficient in linear.coefficient_balls.items():
        axis = alpha.index(1)
        residual = coefficient - chapter6_enclose_binary64(slopes[axis])
        total[0] += residual * base[axis]
        total[1] += residual * direction[axis]
    for polynomial in taylor.homogeneous_polynomials[1:]:
        expansion = evaluate_chapter6_arb_polynomial_direction_expansion(
            polynomial,
            base,
            direction,
        )
        for order, coefficient in enumerate(expansion):
            total[order] += coefficient
    return tuple(total)


def evaluate_chapter6_arb_polynomial_direction_expansion(
    polynomial: Chapter6ArbHomogeneousPolynomial,
    base_coordinates: Sequence[Any],
    direction_coordinates: Sequence[Any],
) -> tuple[Any, ...]:
    """Return coefficients of ``p(base + t direction)`` through its order."""

    if not isinstance(polynomial, Chapter6ArbHomogeneousPolynomial):
        raise TypeError("polynomial has the wrong type")
    if not polynomial.closed:
        raise ValueError("polynomial must be closed")
    base = tuple(base_coordinates)
    direction = tuple(direction_coordinates)
    if len(base) != 3 or len(direction) != 3:
        raise ValueError("base and direction must have three coordinates")
    if any(
        not hasattr(value, "is_finite") or not value.is_finite()
        for value in (*base, *direction)
    ):
        raise ValueError("base and direction coordinates must be finite Arb balls")
    arb, _, _ = _load_flint()
    expansion = [arb(0) for _ in range(polynomial.order + 1)]
    for alpha, coefficient in polynomial.coefficient_balls.items():
        for beta0 in range(alpha[0] + 1):
            for beta1 in range(alpha[1] + 1):
                for beta2 in range(alpha[2] + 1):
                    beta = (beta0, beta1, beta2)
                    power = sum(beta)
                    term = arb(coefficient)
                    for axis in range(3):
                        term *= math.comb(alpha[axis], beta[axis])
                        base_power = alpha[axis] - beta[axis]
                        if base_power:
                            term *= _arb_integer_power(
                                base[axis],
                                base_power,
                                arb,
                            )
                        if beta[axis]:
                            term *= _arb_integer_power(
                                direction[axis],
                                beta[axis],
                                arb,
                            )
                    expansion[power] += term
    return tuple(expansion)

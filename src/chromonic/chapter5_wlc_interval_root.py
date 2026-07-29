"""Fail-closed Decimal Krawczyk certificates for finite-dimensional roots.

The box is expressed in displacement coordinates about the supplied candidate
root.  Consequently the Krawczyk image is
``-C f(0) + (I - C [J](X)) [-r, r]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, localcontext
from numbers import Real
from typing import Sequence


DecimalVector = tuple[Decimal, ...]
DecimalMatrix = tuple[DecimalVector, ...]


@dataclass(frozen=True)
class KrawczykRootCertificate:
    """An outward-rounded local unique-root verdict for one centered box."""

    dimension: int
    krawczyk_lower: DecimalVector
    krawczyk_upper: DecimalVector
    krawczyk_strictly_inside: bool
    tail_gap_positive: bool
    center_residual_enclosed: bool
    directed_rounding_closed: bool
    certified_unique: bool
    status: str


def _failure(status: str, dimension: int = 0) -> KrawczykRootCertificate:
    return KrawczykRootCertificate(
        dimension=dimension,
        krawczyk_lower=(),
        krawczyk_upper=(),
        krawczyk_strictly_inside=False,
        tail_gap_positive=False,
        center_residual_enclosed=False,
        directed_rounding_closed=False,
        certified_unique=False,
        status=status,
    )


def _decimal(value: object) -> Decimal:
    if isinstance(value, bool):
        raise TypeError("interval entries must be real")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, Real):
        result = Decimal.from_float(float(value))
    else:
        raise TypeError("interval entries must be real")
    if not result.is_finite():
        raise ValueError("interval entries must be finite")
    return result


def _vector(values: Sequence[object], name: str) -> DecimalVector:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a nonempty vector")
    result = tuple(_decimal(value) for value in values)
    if not result:
        raise ValueError(f"{name} must be a nonempty vector")
    return result


def _matrix(
    values: Sequence[Sequence[object]], dimension: int, name: str
) -> DecimalMatrix:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be square")
    result = tuple(_vector(row, name) for row in values)
    if len(result) != dimension or any(len(row) != dimension for row in result):
        raise ValueError(f"{name} must be square with the residual dimension")
    return result


def _add_down(left: Decimal, right: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_FLOOR
        return left + right


def _add_up(left: Decimal, right: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        return left + right


def _sub_down(left: Decimal, right: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_FLOOR
        return left - right


def _sub_up(left: Decimal, right: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        return left - right


def _mul_interval(
    left_lower: Decimal,
    left_upper: Decimal,
    right_lower: Decimal,
    right_upper: Decimal,
) -> tuple[Decimal, Decimal]:
    products_down: list[Decimal] = []
    products_up: list[Decimal] = []
    for left in (left_lower, left_upper):
        for right in (right_lower, right_upper):
            with localcontext() as context:
                context.prec = 80
                context.rounding = ROUND_FLOOR
                products_down.append(left * right)
            with localcontext() as context:
                context.prec = 80
                context.rounding = ROUND_CEILING
                products_up.append(left * right)
    return min(products_down), max(products_up)


def _fixed_times_interval_matrix(
    fixed: DecimalMatrix, lower: DecimalMatrix, upper: DecimalMatrix
) -> tuple[DecimalMatrix, DecimalMatrix]:
    dimension = len(fixed)
    result_lower: list[DecimalVector] = []
    result_upper: list[DecimalVector] = []
    for row in range(dimension):
        lower_row: list[Decimal] = []
        upper_row: list[Decimal] = []
        for column in range(dimension):
            entry_lower = Decimal(0)
            entry_upper = Decimal(0)
            for inner in range(dimension):
                product_lower, product_upper = _mul_interval(
                    fixed[row][inner], fixed[row][inner],
                    lower[inner][column], upper[inner][column],
                )
                entry_lower = _add_down(entry_lower, product_lower)
                entry_upper = _add_up(entry_upper, product_upper)
            lower_row.append(entry_lower)
            upper_row.append(entry_upper)
        result_lower.append(tuple(lower_row))
        result_upper.append(tuple(upper_row))
    return tuple(result_lower), tuple(result_upper)


def _interval_matrix_times_centered_box(
    lower: DecimalMatrix, upper: DecimalMatrix, radii: DecimalVector
) -> tuple[DecimalVector, DecimalVector]:
    result_lower: list[Decimal] = []
    result_upper: list[Decimal] = []
    for row in range(len(lower)):
        entry_lower = Decimal(0)
        entry_upper = Decimal(0)
        for column, radius in enumerate(radii):
            product_lower, product_upper = _mul_interval(
                lower[row][column], upper[row][column], -radius, radius
            )
            entry_lower = _add_down(entry_lower, product_lower)
            entry_upper = _add_up(entry_upper, product_upper)
        result_lower.append(entry_lower)
        result_upper.append(entry_upper)
    return tuple(result_lower), tuple(result_upper)


def certify_krawczyk_root(
    *,
    center_residual: Sequence[object] | None,
    center_residual_lower: Sequence[object] | None = None,
    center_residual_upper: Sequence[object] | None = None,
    center_inverse: Sequence[Sequence[object]] | None,
    jacobian_lower: Sequence[Sequence[object]] | None,
    jacobian_upper: Sequence[Sequence[object]] | None,
    box_radii: Sequence[object] | None,
    tail_gap_lower: object | None,
) -> KrawczykRootCertificate:
    """Certify a centered box only when Krawczyk inclusion is strict.

    ``None`` denotes an unavailable enclosure and deliberately yields a false
    certificate rather than estimating the missing data.
    """

    required = (
        center_inverse,
        jacobian_lower,
        jacobian_upper,
        box_radii,
        tail_gap_lower,
    )
    interval_residual_supplied = (
        center_residual_lower is not None or center_residual_upper is not None
    )
    if any(value is None for value in required) or (
        center_residual is None
        and not (
            center_residual_lower is not None
            and center_residual_upper is not None
        )
    ):
        return _failure("missing_enclosure")
    try:
        if interval_residual_supplied:
            if center_residual_lower is None or center_residual_upper is None:
                return _failure("missing_enclosure")
            residual_lower = _vector(
                center_residual_lower, "center_residual_lower"
            )
            residual_upper = _vector(
                center_residual_upper, "center_residual_upper"
            )
        else:
            residual = _vector(center_residual, "center_residual")
            residual_lower = residual
            residual_upper = residual
        dimension = len(residual_lower)
        if len(residual_upper) != dimension:
            return _failure("invalid_enclosure", dimension)
        inverse = _matrix(center_inverse, dimension, "center_inverse")
        jacobian_lo = _matrix(jacobian_lower, dimension, "jacobian_lower")
        jacobian_hi = _matrix(jacobian_upper, dimension, "jacobian_upper")
        radii = _vector(box_radii, "box_radii")
        gap_lower = _decimal(tail_gap_lower)
    except (InvalidOperation, TypeError, ValueError):
        return _failure("invalid_enclosure")
    if len(radii) != dimension or any(radius <= 0 for radius in radii):
        return _failure("invalid_enclosure", dimension)
    if any(
        residual_lower[index] > residual_upper[index]
        for index in range(dimension)
    ):
        return _failure("invalid_enclosure", dimension)
    if any(
        jacobian_lo[row][column] > jacobian_hi[row][column]
        for row in range(dimension)
        for column in range(dimension)
    ):
        return _failure("invalid_enclosure", dimension)

    product_lower, product_upper = _fixed_times_interval_matrix(
        inverse, jacobian_lo, jacobian_hi
    )
    operator_lower: list[DecimalVector] = []
    operator_upper: list[DecimalVector] = []
    for row in range(dimension):
        lower_row: list[Decimal] = []
        upper_row: list[Decimal] = []
        for column in range(dimension):
            identity = Decimal(1) if row == column else Decimal(0)
            lower_row.append(_sub_down(identity, product_upper[row][column]))
            upper_row.append(_sub_up(identity, product_lower[row][column]))
        operator_lower.append(tuple(lower_row))
        operator_upper.append(tuple(upper_row))

    image_lower, image_upper = _interval_matrix_times_centered_box(
        tuple(operator_lower), tuple(operator_upper), radii
    )
    correction_lower: list[Decimal] = []
    correction_upper: list[Decimal] = []
    for row in range(dimension):
        value_lower = Decimal(0)
        value_upper = Decimal(0)
        for column in range(dimension):
            product_lower, product_upper = _mul_interval(
                inverse[row][column], inverse[row][column],
                residual_lower[column], residual_upper[column],
            )
            value_lower = _add_down(value_lower, product_lower)
            value_upper = _add_up(value_upper, product_upper)
        correction_lower.append(-value_upper)
        correction_upper.append(-value_lower)
    krawczyk_lower = tuple(
        _add_down(correction_lower[index], image_lower[index])
        for index in range(dimension)
    )
    krawczyk_upper = tuple(
        _add_up(correction_upper[index], image_upper[index])
        for index in range(dimension)
    )
    strictly_inside = all(
        krawczyk_lower[index] > -radii[index]
        and krawczyk_upper[index] < radii[index]
        for index in range(dimension)
    )
    tail_gap_positive = gap_lower > 0
    certified = strictly_inside and tail_gap_positive
    status = (
        "krawczyk_unique_root_certified"
        if certified
        else "krawczyk_not_strictly_inside"
        if not strictly_inside
        else "tail_gap_not_positive"
    )
    return KrawczykRootCertificate(
        dimension=dimension,
        krawczyk_lower=krawczyk_lower,
        krawczyk_upper=krawczyk_upper,
        krawczyk_strictly_inside=strictly_inside,
        tail_gap_positive=tail_gap_positive,
        center_residual_enclosed=True,
        directed_rounding_closed=True,
        certified_unique=certified,
        status=status,
    )

"""Arb block-matrix jets for the finite Chapter 6 WLC response."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any


@dataclass(frozen=True)
class Chapter6ArbMatrixExponentialJet:
    """Arb-enclosed Taylor coefficient blocks of one matrix exponential."""

    order: int
    block_size: int
    contour_length: float
    precision_bits: int
    toeplitz_dimension: int
    coefficient_blocks: tuple[Any, ...]
    maximum_input_radius: float
    maximum_output_radius: float
    arb_backend_available: bool
    binary64_inputs_enclosed: bool
    block_jet_arithmetic_closed: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.arb_backend_available
            and self.binary64_inputs_enclosed
            and self.block_jet_arithmetic_closed
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_matrix_exponential_jet_closed"
        )


def _load_flint() -> tuple[Any, Any, Any]:
    try:
        from flint import arb, arb_mat, ctx
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "python-flint is required for the Chapter 6 Arb checker"
        ) from error
    return arb, arb_mat, ctx


def chapter6_arb_backend_available() -> bool:
    """Return whether the optional python-flint backend imports successfully."""

    try:
        _load_flint()
    except RuntimeError:
        return False
    return True


def chapter6_enclose_binary64(value: float, ulps: int = 1) -> Any:
    """Return an Arb ball containing one binary64 value and its ulp error."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("value must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError("value must be a finite real scalar")
    if isinstance(ulps, bool) or not isinstance(ulps, Integral):
        raise TypeError("ulps must be a positive integer")
    ulp_count = int(ulps)
    if ulp_count <= 0:
        raise ValueError("ulps must be a positive integer")
    arb, _, _ = _load_flint()
    return _enclose_binary64_with_arb(scalar, ulp_count, arb)


def _enclose_binary64_with_arb(scalar: float, ulps: int, arb: Any) -> Any:
    radius = float(ulps * math.ulp(scalar))
    return arb(f"{scalar!r} +/- {radius!r}")


def _validated_coefficients(
    coefficients: object,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    if isinstance(coefficients, (str, bytes)):
        raise TypeError("coefficients must be a sequence of square matrices")
    try:
        raw_blocks = tuple(coefficients)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "coefficients must be a sequence of square matrices"
        ) from error
    if len(raw_blocks) == 0:
        raise ValueError("coefficients must contain at least one matrix")
    if len(raw_blocks) > 5:
        raise ValueError("jet order cannot exceed four")

    converted = []
    block_size = None
    for block in raw_blocks:
        if isinstance(block, (str, bytes)):
            raise TypeError("every coefficient must be a square matrix")
        try:
            rows = tuple(block)
        except TypeError as error:
            raise TypeError("every coefficient must be a square matrix") from error
        if block_size is None:
            block_size = len(rows)
            if block_size == 0:
                raise ValueError("coefficient matrices cannot be empty")
        if len(rows) != block_size:
            raise ValueError("coefficient matrices must have the same square shape")
        converted_rows = []
        for row in rows:
            if isinstance(row, (str, bytes)):
                raise TypeError("every coefficient must be a square matrix")
            try:
                entries = tuple(row)
            except TypeError as error:
                raise TypeError(
                    "every coefficient must be a square matrix"
                ) from error
            if len(entries) != block_size:
                raise ValueError("every coefficient must be a square matrix")
            converted_entries = []
            for entry in entries:
                if isinstance(entry, bool) or not isinstance(entry, Real):
                    raise TypeError("coefficient entries must be finite reals")
                scalar = float(entry)
                if not math.isfinite(scalar):
                    raise ValueError("coefficient entries must be finite reals")
                converted_entries.append(scalar)
            converted_rows.append(tuple(converted_entries))
        converted.append(tuple(converted_rows))
    return tuple(converted)


def _precision_bits(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("precision_bits must be an integer")
    precision = int(value)
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    return precision


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _build_block_toeplitz(
    coefficients: tuple[tuple[tuple[float, ...], ...], ...],
    arb: Any,
    arb_mat: Any,
) -> tuple[Any, tuple[Any, ...]]:
    order = len(coefficients) - 1
    block_size = len(coefficients[0])
    dimension = (order + 1) * block_size
    matrix = arb_mat(dimension, dimension)
    enclosed_entries = []
    for block_offset, coefficient in enumerate(coefficients):
        enclosed = tuple(
            tuple(
                _enclose_binary64_with_arb(entry, 1, arb)
                for entry in row
            )
            for row in coefficient
        )
        enclosed_entries.extend(entry for row in enclosed for entry in row)
        for block_row in range(order + 1 - block_offset):
            block_column = block_row + block_offset
            for row in range(block_size):
                for column in range(block_size):
                    matrix[
                        block_row * block_size + row,
                        block_column * block_size + column,
                    ] = enclosed[row][column]
    return matrix, tuple(enclosed_entries)


def chapter6_arb_block_toeplitz_matrix(
    coefficients: object,
    precision_bits: int = 128,
) -> Any:
    """Build the Arb upper block-Toeplitz matrix for one generator jet."""

    converted = _validated_coefficients(coefficients)
    precision = _precision_bits(precision_bits)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        matrix, _ = _build_block_toeplitz(converted, arb, arb_mat)
        return matrix
    finally:
        ctx.prec = previous


def _extract_block(
    matrix: Any,
    block_column: int,
    block_size: int,
    arb_mat: Any,
) -> Any:
    block = arb_mat(block_size, block_size)
    for row in range(block_size):
        for column in range(block_size):
            block[row, column] = matrix[
                row,
                block_column * block_size + column,
            ]
    return block


def evaluate_chapter6_arb_matrix_exponential_jet(
    coefficients: object,
    contour_length: float,
    precision_bits: int = 128,
) -> Chapter6ArbMatrixExponentialJet:
    """Enclose Taylor coefficient blocks of ``exp(contour_length*B(t))``."""

    converted = _validated_coefficients(coefficients)
    contour = _positive_real(contour_length, "contour_length")
    precision = _precision_bits(precision_bits)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        toeplitz, inputs = _build_block_toeplitz(converted, arb, arb_mat)
        contour_ball = _enclose_binary64_with_arb(contour, 1, arb)
        exponential = (toeplitz * contour_ball).exp()
        block_size = len(converted[0])
        blocks = tuple(
            _extract_block(exponential, order, block_size, arb_mat)
            for order in range(len(converted))
        )
        input_balls = (*inputs, contour_ball)
        input_enclosed = bool(
            all(value.is_finite() for value in input_balls)
            and all(
                ball.contains(source)
                for ball, source in zip(
                    inputs,
                    (
                        entry
                        for block in converted
                        for row in block
                        for entry in row
                    ),
                )
            )
            and contour_ball.contains(contour)
        )
        output_entries = tuple(
            block[row, column]
            for block in blocks
            for row in range(block_size)
            for column in range(block_size)
        )
        output_closed = bool(
            all(entry.is_finite() for entry in output_entries)
        )
        maximum_input_radius = max(
            float(value.rad()) for value in input_balls
        )
        maximum_output_radius = max(
            float(value.rad()) for value in output_entries
        )
    finally:
        ctx.prec = previous
    closed = bool(input_enclosed and output_closed)
    return Chapter6ArbMatrixExponentialJet(
        order=len(converted) - 1,
        block_size=block_size,
        contour_length=contour,
        precision_bits=precision,
        toeplitz_dimension=len(converted) * block_size,
        coefficient_blocks=blocks,
        maximum_input_radius=maximum_input_radius,
        maximum_output_radius=maximum_output_radius,
        arb_backend_available=True,
        binary64_inputs_enclosed=input_enclosed,
        block_jet_arithmetic_closed=output_closed,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_matrix_exponential_jet_closed"
            if closed
            else "chapter6_arb_matrix_exponential_jet_not_closed"
        ),
    )

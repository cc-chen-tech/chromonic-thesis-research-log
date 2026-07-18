#!/usr/bin/env python3
"""Check the Arb block-matrix exponential jet arithmetic primitive."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet,
)


CHAPTER6_ARB_PRECISION_BITS = 128
CHAPTER6_ARB_MAXIMUM_ORDER = 4


@dataclass(frozen=True)
class Chapter6WLCArbBlockJetRow:
    maximum_order: int
    precision_bits: int
    scalar_affine_maximum_output_radius: float
    scalar_quadratic_maximum_output_radius: float
    noncommuting_first_midpoint_error: float
    noncommuting_second_midpoint_error: float
    arb_backend_available: bool
    binary64_inputs_enclosed: bool
    scalar_affine_identity_enclosed: bool
    scalar_quadratic_identity_enclosed: bool
    noncommuting_diagnostic_checked: bool
    block_jet_identity_enclosed: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _scalar_affine_diagnostic():
    base = 0.2
    direction = -0.35
    contour = 1.7
    coefficients = (
        ((base,),),
        ((direction,),),
        ((0.0,),),
        ((0.0,),),
        ((0.0,),),
    )
    result = evaluate_chapter6_arb_matrix_exponential_jet(
        coefficients,
        contour_length=contour,
        precision_bits=CHAPTER6_ARB_PRECISION_BITS,
    )
    enclosed = all(
        block[0, 0].contains(
            math.exp(contour * base)
            * (contour * direction) ** order
            / math.factorial(order)
        )
        for order, block in enumerate(result.coefficient_blocks)
    )
    return result, bool(enclosed)


def _scalar_quadratic_diagnostic():
    base = -0.1
    linear = 0.4
    quadratic = -0.3
    contour = 2.0
    coefficients = (
        ((base,),),
        ((linear,),),
        ((quadratic,),),
    )
    result = evaluate_chapter6_arb_matrix_exponential_jet(
        coefficients,
        contour_length=contour,
        precision_bits=CHAPTER6_ARB_PRECISION_BITS,
    )
    expected = math.exp(contour * base) * (
        contour * quadratic + 0.5 * (contour * linear) ** 2
    )
    return result, bool(result.coefficient_blocks[2][0, 0].contains(expected))


def _arb_matrix(values, arb_mat):
    size = len(values)
    matrix = arb_mat(size, size)
    for row in range(size):
        for column in range(size):
            matrix[row, column] = chapter6_enclose_binary64(
                values[row][column]
            )
    return matrix


def _maximum_midpoint_error(left, right) -> float:
    return max(
        abs(float(left[row, column].mid()) - float(right[row, column].mid()))
        for row in range(left.nrows())
        for column in range(left.ncols())
    )


def _noncommuting_diagnostic() -> tuple[float, float]:
    from flint import arb_mat, ctx

    previous = ctx.prec
    try:
        ctx.prec = CHAPTER6_ARB_PRECISION_BITS
        base_values = ((0.1, 0.3), (0.3, -0.2))
        direction_values = ((0.4, -0.1), (-0.1, 0.2))
        zero = ((0.0, 0.0), (0.0, 0.0))
        contour = 0.8
        result = evaluate_chapter6_arb_matrix_exponential_jet(
            (base_values, direction_values, zero, zero, zero),
            contour_length=contour,
            precision_bits=CHAPTER6_ARB_PRECISION_BITS,
        )
        base = _arb_matrix(base_values, arb_mat)
        direction = _arb_matrix(direction_values, arb_mat)
        contour_ball = chapter6_enclose_binary64(contour)
        step = chapter6_enclose_binary64(1e-4)
        center = (base * contour_ball).exp()
        plus = ((base + direction * step) * contour_ball).exp()
        minus = ((base - direction * step) * contour_ball).exp()
        first = (plus - minus) * (1 / (2 * step))
        second = (plus - center * 2 + minus) * (1 / (step**2))
        jet_first = result.coefficient_blocks[1]
        jet_second = result.coefficient_blocks[2] * 2
        return (
            _maximum_midpoint_error(first, jet_first),
            _maximum_midpoint_error(second, jet_second),
        )
    finally:
        ctx.prec = previous


def _evaluate_row(full: bool) -> Chapter6WLCArbBlockJetRow:
    if not isinstance(full, bool):
        raise TypeError("full must be boolean")
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    affine, affine_identity = _scalar_affine_diagnostic()
    quadratic, quadratic_identity = _scalar_quadratic_diagnostic()
    first_error = 0.0
    second_error = 0.0
    checked = False
    if full:
        first_error, second_error = _noncommuting_diagnostic()
        checked = True
    block_identity = bool(
        affine.closed
        and quadratic.closed
        and affine_identity
        and quadratic_identity
        and (not full or (first_error < 1e-6 and second_error < 1e-6))
    )
    return Chapter6WLCArbBlockJetRow(
        maximum_order=CHAPTER6_ARB_MAXIMUM_ORDER,
        precision_bits=CHAPTER6_ARB_PRECISION_BITS,
        scalar_affine_maximum_output_radius=affine.maximum_output_radius,
        scalar_quadratic_maximum_output_radius=quadratic.maximum_output_radius,
        noncommuting_first_midpoint_error=first_error,
        noncommuting_second_midpoint_error=second_error,
        arb_backend_available=True,
        binary64_inputs_enclosed=bool(
            affine.binary64_inputs_enclosed
            and quadratic.binary64_inputs_enclosed
        ),
        scalar_affine_identity_enclosed=affine_identity,
        scalar_quadratic_identity_enclosed=quadratic_identity,
        noncommuting_diagnostic_checked=checked,
        block_jet_identity_enclosed=block_identity,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if block_identity else "open",
    )


def _failed_gate(
    row: Chapter6WLCArbBlockJetRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCArbBlockJetRow):
        return "row_type"
    diagnostics = (
        row.scalar_affine_maximum_output_radius,
        row.scalar_quadratic_maximum_output_radius,
        row.noncommuting_first_midpoint_error,
        row.noncommuting_second_midpoint_error,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in diagnostics):
        return "row_finite"
    if not (
        row.maximum_order == CHAPTER6_ARB_MAXIMUM_ORDER
        and row.precision_bits == CHAPTER6_ARB_PRECISION_BITS
        and row.arb_backend_available
        and row.binary64_inputs_enclosed
    ):
        return "backend"
    if not (
        row.scalar_affine_identity_enclosed
        and row.scalar_quadratic_identity_enclosed
        and row.block_jet_identity_enclosed
        and row.scalar_affine_maximum_output_radius > 0.0
        and row.scalar_quadratic_maximum_output_radius > 0.0
    ):
        return "block_identity"
    if expected_full:
        if not (
            row.noncommuting_diagnostic_checked
            and row.noncommuting_first_midpoint_error < 1e-6
            and row.noncommuting_second_midpoint_error < 1e-6
        ):
            return "noncommuting_diagnostic"
    elif row.noncommuting_diagnostic_checked:
        return "mode_boundary"
    if not (
        not row.finite_length_interval_certified
        and not row.finite_angular_interval_certified
        and not row.finite_low_tensor_certified
        and not row.finite_low_block_certified
        and not row.low_projection_certified
        and not row.source_specific_p2_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter6WLCArbBlockJetRow] = _evaluate_row,
) -> int:
    args = _arguments(argv)
    full = args.mode == "full"
    try:
        row = row_evaluator(full)
    except RuntimeError as error:
        print(f"check=failed:backend:{error}")
        return 2
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={args.mode}")
    print(f"precision_bits={row.precision_bits}")
    print(
        "scalar_affine_maximum_output_radius="
        f"{row.scalar_affine_maximum_output_radius:.12g}"
    )
    print(
        "scalar_quadratic_maximum_output_radius="
        f"{row.scalar_quadratic_maximum_output_radius:.12g}"
    )
    print(
        "noncommuting_first_midpoint_error="
        f"{row.noncommuting_first_midpoint_error:.12g}"
    )
    print(
        "noncommuting_second_midpoint_error="
        f"{row.noncommuting_second_midpoint_error:.12g}"
    )
    print(f"arb_backend_available={int(row.arb_backend_available)}")
    print(f"binary64_inputs_enclosed={int(row.binary64_inputs_enclosed)}")
    print(f"block_jet_identity_enclosed={int(row.block_jet_identity_enclosed)}")
    print(
        "finite_length_interval_certified="
        f"{int(row.finite_length_interval_certified)}"
    )
    print(
        "finite_angular_interval_certified="
        f"{int(row.finite_angular_interval_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 Arb block-jet arithmetic is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

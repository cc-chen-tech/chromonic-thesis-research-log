#!/usr/bin/env python3
"""Check the finite fixed-mass low-response tensor diagnostic."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_contraction as source_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_fixed_mass_response_tensor,
    evaluate_chapter6_wlc_low_tensor_remainder_target,
)


CHAPTER6_LOW_TENSOR_FULL_STEPS = (3e-4, 1e-4, 3e-5)
CHAPTER6_LOW_TENSOR_SMOKE_STEPS = (3e-4, 1e-4)
CHAPTER6_LOW_TENSOR_RESPONSE_STEPS = (3e-6, 1e-6)
CHAPTER6_LOW_TENSOR_MASS_TOLERANCE = 1e-12
CHAPTER6_LOW_TENSOR_SMOKE_VARIATION = 0.345773256870
CHAPTER6_LOW_TENSOR_SMOKE_EMBEDDING = 2.02922674793


@dataclass(frozen=True)
class Chapter6WLCLowTensorRow:
    direction_count: int
    tensor_steps: tuple[float, ...]
    response_jacobian_steps: tuple[float, ...]
    direction_degrees: tuple[int, ...]
    slice_operator_norms: tuple[float, ...]
    tensor_frobenius_norm: float
    slice_cauchy_bound: float
    tensor_norm_upper_diagnostic: float
    maximum_mass_residual: float
    maximum_tensor_permutation_defect: float
    step_spread_allowance: float
    arithmetic_allowance: float
    working_field_radius: float
    total_interaction_embedding: float
    low_response_variation_budget: float
    working_energy_radius: float
    linear_variation_diagnostic: float
    outward_remainder_allowance: float
    outward_tensor_variation_allowance: float
    target_from_live_sobolev_row: bool
    finite_tensor_diagnostic_closed: bool
    remainder_target_positive: bool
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


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-8, atol=2e-10))


def _failed_gate(
    row: Chapter6WLCLowTensorRow,
    *,
    expected_direction_count: int,
    expected_step_count: int,
) -> str | None:
    if not isinstance(row, Chapter6WLCLowTensorRow):
        return "row_type"
    finite = np.asarray(
        [
            *row.tensor_steps,
            *row.response_jacobian_steps,
            *row.slice_operator_norms,
            row.tensor_frobenius_norm,
            row.slice_cauchy_bound,
            row.tensor_norm_upper_diagnostic,
            row.maximum_mass_residual,
            row.maximum_tensor_permutation_defect,
            row.step_spread_allowance,
            row.arithmetic_allowance,
            row.working_field_radius,
            row.total_interaction_embedding,
            row.low_response_variation_budget,
            row.working_energy_radius,
            row.linear_variation_diagnostic,
            row.outward_remainder_allowance,
            row.outward_tensor_variation_allowance,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    if not (
        isinstance(row.direction_count, (Integral, np.integer))
        and not isinstance(row.direction_count, (bool, np.bool_))
        and row.direction_count == expected_direction_count
        and len(row.direction_degrees) == expected_direction_count
        and len(row.slice_operator_norms) == expected_direction_count
        and len(row.tensor_steps) == expected_step_count
        and len(row.response_jacobian_steps) == 2
    ):
        return "shape"
    if not (
        row.finite_tensor_diagnostic_closed
        and row.maximum_mass_residual < 1e-10
        and 0.0 <= row.maximum_tensor_permutation_defect < 1e-3
        and 0.0 <= row.step_spread_allowance < 1e-2
        and row.arithmetic_allowance > 0.0
        and all(value > 0.0 for value in row.slice_operator_norms)
        and row.tensor_frobenius_norm >= row.slice_cauchy_bound
        and _close(
            row.slice_cauchy_bound,
            float(np.linalg.norm(row.slice_operator_norms)),
        )
        and row.tensor_norm_upper_diagnostic
        >= row.slice_cauchy_bound + row.step_spread_allowance
    ):
        return "tensor_diagnostic"
    expected_energy_radius = (
        row.working_field_radius / row.total_interaction_embedding
    )
    expected_linear = (
        row.tensor_norm_upper_diagnostic * expected_energy_radius
    )
    expected_remainder = row.low_response_variation_budget - expected_linear
    expected_tensor_variation = expected_remainder / expected_energy_radius
    if not (
        row.working_field_radius > 0.0
        and row.total_interaction_embedding > 0.0
        and _close(row.working_energy_radius, expected_energy_radius)
        and _close(row.linear_variation_diagnostic, expected_linear)
        and _close(row.outward_remainder_allowance, expected_remainder)
        and _close(
            row.outward_tensor_variation_allowance,
            expected_tensor_variation,
        )
        and row.remainder_target_positive == (expected_remainder > 0.0)
        and row.remainder_target_positive
    ):
        return "remainder_target"
    if not (
        not row.finite_low_tensor_certified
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


def _authoritative_l160_sobolev_row():
    prior_field = None
    final = None
    for maximum_degree in (80, 120, 160):
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(maximum_degree // 2, dtype=float)
            initial_field[: len(prior_field)] = prior_field
        final, prior_field = sobolev_checker._evaluate_authoritative_row(
            maximum_degree,
            initial_field,
        )
    if final is None:
        raise RuntimeError("L160 Sobolev target was not generated")
    return final


def _evaluate_authoritative_row(full: bool) -> Chapter6WLCLowTensorRow:
    if not isinstance(full, (bool, np.bool_)):
        raise TypeError("full must be boolean")
    direction_count = 30 if full else 4
    tensor_steps = (
        CHAPTER6_LOW_TENSOR_FULL_STEPS
        if full
        else CHAPTER6_LOW_TENSOR_SMOKE_STEPS
    )
    tensor = evaluate_chapter6_wlc_fixed_mass_response_tensor(
        source_checker._authoritative_l60_root(),
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
        direction_count=direction_count,
        tensor_steps=tensor_steps,
        response_jacobian_steps=CHAPTER6_LOW_TENSOR_RESPONSE_STEPS,
        mass_tolerance=CHAPTER6_LOW_TENSOR_MASS_TOLERANCE,
    )
    if full:
        sobolev = _authoritative_l160_sobolev_row()
        embedding = sobolev.total_interaction_embedding
        variation = sobolev.low_response_variation_budget
    else:
        embedding = CHAPTER6_LOW_TENSOR_SMOKE_EMBEDDING
        variation = CHAPTER6_LOW_TENSOR_SMOKE_VARIATION
    target = evaluate_chapter6_wlc_low_tensor_remainder_target(
        tensor,
        working_field_radius=0.07,
        total_interaction_embedding=embedding,
        low_response_variation_budget=variation,
    )
    provisional = Chapter6WLCLowTensorRow(
        direction_count=direction_count,
        tensor_steps=tuple(float(value) for value in tensor.tensor_steps),
        response_jacobian_steps=tuple(
            float(value) for value in tensor.response_jacobian_steps
        ),
        direction_degrees=tuple(int(value) for value in tensor.direction_degrees),
        slice_operator_norms=tuple(
            float(value) for value in tensor.slice_operator_norms[-1]
        ),
        tensor_frobenius_norm=float(tensor.tensor_frobenius_norms[-1]),
        slice_cauchy_bound=float(tensor.slice_cauchy_bounds[-1]),
        tensor_norm_upper_diagnostic=float(
            tensor.finite_tensor_norm_upper_diagnostic
        ),
        maximum_mass_residual=float(tensor.maximum_mass_residual),
        maximum_tensor_permutation_defect=float(
            tensor.maximum_tensor_permutation_defect
        ),
        step_spread_allowance=float(tensor.step_spread_allowance),
        arithmetic_allowance=float(tensor.arithmetic_allowance),
        working_field_radius=float(target.working_field_radius),
        total_interaction_embedding=float(target.total_interaction_embedding),
        low_response_variation_budget=float(
            target.low_response_variation_budget
        ),
        working_energy_radius=float(target.working_energy_radius),
        linear_variation_diagnostic=float(
            target.linear_variation_diagnostic
        ),
        outward_remainder_allowance=float(
            target.outward_remainder_allowance
        ),
        outward_tensor_variation_allowance=float(
            target.outward_tensor_variation_allowance
        ),
        target_from_live_sobolev_row=bool(full),
        finite_tensor_diagnostic_closed=bool(
            tensor.finite_tensor_diagnostic_closed
        ),
        remainder_target_positive=bool(target.remainder_target_positive),
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="not_closed",
    )
    status = (
        "closed"
        if _failed_gate(
            replace(provisional, status="closed"),
            expected_direction_count=direction_count,
            expected_step_count=len(tensor_steps),
        )
        is None
        else "not_closed"
    )
    return replace(provisional, status=status)


def _print_row(row: Chapter6WLCLowTensorRow) -> None:
    print(f"direction_count={row.direction_count}")
    print(
        "slice_operator_norms="
        + ",".join(f"{value:.12g}" for value in row.slice_operator_norms)
    )
    print(f"tensor_frobenius_norm={row.tensor_frobenius_norm:.12g}")
    print(f"slice_cauchy_bound={row.slice_cauchy_bound:.12g}")
    print(
        "tensor_norm_upper_diagnostic="
        f"{row.tensor_norm_upper_diagnostic:.12g}"
    )
    print(f"maximum_mass_residual={row.maximum_mass_residual:.12g}")
    print(
        "maximum_tensor_permutation_defect="
        f"{row.maximum_tensor_permutation_defect:.12g}"
    )
    print(f"step_spread_allowance={row.step_spread_allowance:.12g}")
    print(f"working_energy_radius={row.working_energy_radius:.12g}")
    print(
        "linear_variation_diagnostic="
        f"{row.linear_variation_diagnostic:.12g}"
    )
    print(
        "outward_remainder_allowance="
        f"{row.outward_remainder_allowance:.12g}"
    )
    print(
        "outward_tensor_variation_allowance="
        f"{row.outward_tensor_variation_allowance:.12g}"
    )
    print(f"status={row.status}")


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter6WLCLowTensorRow] = (
        _evaluate_authoritative_row
    ),
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    print(f"mode={arguments.mode}")
    try:
        row = row_evaluator(full)
    except (
        ArithmeticError,
        RuntimeError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=authoritative_source")
        print("check=failed: low tensor row could not be generated")
        return 1
    failure = _failed_gate(
        row,
        expected_direction_count=(30 if full else 4),
        expected_step_count=(3 if full else 2),
    )
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: low tensor row did not close")
        return 1
    _print_row(row)
    print("finite_low_tensor_certified=0")
    print("finite_low_block_certified=0")
    print("low_projection_certified=0")
    print("source_specific_p2_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: Chapter 6 WLC low tensor audit is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

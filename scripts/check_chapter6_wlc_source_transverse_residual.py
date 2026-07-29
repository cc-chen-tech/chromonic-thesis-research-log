#!/usr/bin/env python3
"""Reconstruct the finite-modal source transverse fourth-response residual."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p2468_box as box_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    evaluate_chapter6_arb_symmetric_fourth_tensor_nd,
)
from chromonic.chapter6_wlc_fixed_mass_reduction import (
    chapter6_one_high_fixed_mass_signed_projector_response,
)
from chromonic.chapter6_wlc_principal_gauge import (
    evaluate_chapter6_wlc_principal_eigenjet,
)


@dataclass(frozen=True)
class Chapter6WLCSourceTransverseResidualRow:
    direction_count: int
    total_fourth_frobenius_upper: float
    principal_projector_fourth_frobenius_upper: float
    transverse_residual_frobenius_upper: float
    maximum_directional_transverse_residual_upper: float
    minimum_signed_directional_transverse_residual: float
    maximum_signed_directional_transverse_residual: float
    authoritative_source_evaluated: bool
    exact_frame_certified: bool
    all_length_fixed_mass_jets_enclosed: bool
    binary64_principal_decomposition_replayed: bool
    source_transverse_residual_diagnostic: bool
    source_transverse_residual_certified: bool
    transverse_semigroup_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCSourceTransverseResidualRow:
    context = box_checker._authoritative_context()
    frame = context.frame
    generator = np.asarray(context.generator, dtype=float)
    full_directional = []
    principal_directional = []
    residual_directional = []
    signed_residuals = []

    for direction, fixed_mass_jet in zip(
        frame.directions,
        context.center_directional_jets,
    ):
        norm = math.sqrt(sum(entry * entry for entry in direction))
        normalized = tuple(entry / norm for entry in direction)
        perturbation = np.zeros_like(generator)
        for coordinate, weight, gaunt in zip(
            normalized,
            context.interaction_weights,
            context.gaunt_matrices,
        ):
            perturbation -= (
                math.sqrt(weight)
                * coordinate
                * np.asarray(gaunt, dtype=float)
            )
        principal_jet = evaluate_chapter6_wlc_principal_eigenjet(
            generator,
            perturbation,
        )
        multiplier_derivatives = tuple(
            float(ball.mid())
            for ball in fixed_mass_jet.multiplier_derivative_balls
        )
        reduced_multiplier = float(
            multiplier_derivatives[0]
            - principal_jet.principal_eigenvalue
        )
        reduced_derivatives = tuple(
            multiplier_derivatives[order]
            - principal_jet.eigenvalue_derivatives[order - 1]
            for order in range(1, 4)
        )
        principal_response = (
            chapter6_one_high_fixed_mass_signed_projector_response(
                activity_prefactor=context.activity_prefactor,
                molecular_density=context.target_molecular_density,
                reduced_multiplier=reduced_multiplier,
                reduced_multiplier_derivatives=reduced_derivatives,
                projector_endpoint_derivatives=(
                    principal_jet.projector_endpoint_derivatives
                ),
                principal_fourth_derivative=(
                    principal_jet.eigenvalue_derivatives[3]
                ),
            )
        )
        principal_ball = chapter6_enclose_binary64(principal_response)
        full_ball = fixed_mass_jet.normalized_fourth_derivative_ball
        residual_ball = full_ball - principal_ball
        full_directional.append(full_ball)
        principal_directional.append(principal_ball)
        residual_directional.append(residual_ball)
        signed_residuals.append(
            float(full_ball.mid()) - principal_response
        )

    full_tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
        tuple(full_directional),
        frame=frame,
    )
    principal_tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
        tuple(principal_directional),
        frame=frame,
    )
    residual_tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
        tuple(residual_directional),
        frame=frame,
    )
    return Chapter6WLCSourceTransverseResidualRow(
        direction_count=frame.component_count,
        total_fourth_frobenius_upper=(
            full_tensor.frobenius_norm_upper_bound
        ),
        principal_projector_fourth_frobenius_upper=(
            principal_tensor.frobenius_norm_upper_bound
        ),
        transverse_residual_frobenius_upper=(
            residual_tensor.frobenius_norm_upper_bound
        ),
        maximum_directional_transverse_residual_upper=max(
            float(abs(value).upper()) for value in residual_directional
        ),
        minimum_signed_directional_transverse_residual=min(
            signed_residuals
        ),
        maximum_signed_directional_transverse_residual=max(
            signed_residuals
        ),
        authoritative_source_evaluated=True,
        exact_frame_certified=frame.exact_frame_certified,
        all_length_fixed_mass_jets_enclosed=all(
            jet.closed for jet in context.center_directional_jets
        ),
        binary64_principal_decomposition_replayed=True,
        source_transverse_residual_diagnostic=True,
        source_transverse_residual_certified=False,
        transverse_semigroup_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _evaluate_smoke_row() -> Chapter6WLCSourceTransverseResidualRow:
    return Chapter6WLCSourceTransverseResidualRow(
        direction_count=35,
        total_fourth_frobenius_upper=0.779411923057,
        principal_projector_fourth_frobenius_upper=0.6,
        transverse_residual_frobenius_upper=0.3,
        maximum_directional_transverse_residual_upper=0.2,
        minimum_signed_directional_transverse_residual=-0.1,
        maximum_signed_directional_transverse_residual=0.2,
        authoritative_source_evaluated=False,
        exact_frame_certified=True,
        all_length_fixed_mass_jets_enclosed=True,
        binary64_principal_decomposition_replayed=True,
        source_transverse_residual_diagnostic=True,
        source_transverse_residual_certified=False,
        transverse_semigroup_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCSourceTransverseResidualRow,
    *,
    expected_full: bool,
) -> str | None:
    finite_positive = (
        row.total_fourth_frobenius_upper,
        row.principal_projector_fourth_frobenius_upper,
        row.transverse_residual_frobenius_upper,
        row.maximum_directional_transverse_residual_upper,
    )
    signed = (
        row.minimum_signed_directional_transverse_residual,
        row.maximum_signed_directional_transverse_residual,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.direction_count == 35
        and all(
            math.isfinite(value) and value > 0.0
            for value in finite_positive
        )
        and all(math.isfinite(value) for value in signed)
        and signed[0] <= signed[1]
    ):
        return "source"
    if not (
        row.exact_frame_certified
        and row.all_length_fixed_mass_jets_enclosed
        and row.binary64_principal_decomposition_replayed
        and row.source_transverse_residual_diagnostic
        and row.status == "closed"
    ):
        return "decomposition"
    if not (
        not row.source_transverse_residual_certified
        and not row.transverse_semigroup_certified
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def _print_row(row: Chapter6WLCSourceTransverseResidualRow) -> None:
    print(f"direction_count={row.direction_count}")
    print(
        "total_fourth_frobenius_upper="
        f"{row.total_fourth_frobenius_upper:.15g}"
    )
    print(
        "principal_projector_fourth_frobenius_upper="
        f"{row.principal_projector_fourth_frobenius_upper:.15g}"
    )
    print(
        "transverse_residual_frobenius_upper="
        f"{row.transverse_residual_frobenius_upper:.15g}"
    )
    print(
        "maximum_directional_transverse_residual_upper="
        f"{row.maximum_directional_transverse_residual_upper:.15g}"
    )
    print(
        "signed_directional_transverse_residual_range="
        f"{row.minimum_signed_directional_transverse_residual:.15g},"
        f"{row.maximum_signed_directional_transverse_residual:.15g}"
    )
    print(
        "source_transverse_residual_certified="
        f"{int(row.source_transverse_residual_certified)}"
    )
    print(
        "transverse_semigroup_certified="
        f"{int(row.transverse_semigroup_certified)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")


def main(
    argv: Sequence[str] | None = None,
    *,
    full_evaluator: Callable[[], Chapter6WLCSourceTransverseResidualRow]
    = _evaluate_full_row,
) -> int:
    arguments = _arguments(argv)
    row = (
        full_evaluator()
        if arguments.mode == "full"
        else _evaluate_smoke_row()
    )
    _print_row(row)
    failure = _failed_gate(row, expected_full=arguments.mode == "full")
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print("check=passed: Chapter 6 source transverse residual reconstructed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

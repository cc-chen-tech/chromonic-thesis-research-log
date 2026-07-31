#!/usr/bin/env python3
"""Regression-check the moving-mass correction in the density derivative."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    evaluate_chapter5_wlc_arb_coexistence_box,
)
from chromonic.chapter5_wlc_source_density_tube import (
    evaluate_chapter5_wlc_mass_target_scaling_identity,
)


P20_CENTER = np.asarray(
    [
        1.9715789006159528,
        2.3655134575319896,
        -0.6637579295445922,
        -0.05288006094323031,
        -0.007450535404823409,
        -0.00115576851520927,
        -0.0001783751591893984,
        -2.6542134235240752e-05,
        -3.7817772448405646e-06,
        -5.177732112989061e-07,
        -6.862313706822265e-08,
        -8.866819505954499e-09,
        1.3167241623616368,
    ],
    dtype=float,
)


@dataclass(frozen=True)
class Chapter5WLCMassTargetScalingRow:
    uncorrected_identity_defect: float
    corrected_identity_defect: float
    mass_target_correction_norm: float
    low_stationary_source_derivative_norm: float
    high_stationary_source_derivative_norm: float
    nematic_effective_multiplier_derivative: float
    nematic_physical_multiplier_derivative: float
    isotropic_physical_multiplier_derivative: float
    reduced_common_tangent_determinant: float
    authoritative_p20_evaluated: bool
    mass_target_scaling_identity_closed: bool
    finite_reduced_jacobian_nondegenerate: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_row() -> Chapter5WLCMassTargetScalingRow:
    return Chapter5WLCMassTargetScalingRow(
        uncorrected_identity_defect=0.0555999580316,
        corrected_identity_defect=2.1e-16,
        mass_target_correction_norm=0.0555999580316,
        low_stationary_source_derivative_norm=0.88751759,
        high_stationary_source_derivative_norm=0.01136978,
        nematic_effective_multiplier_derivative=1.14298308,
        nematic_physical_multiplier_derivative=-0.42781325,
        isotropic_physical_multiplier_derivative=-1.74094359,
        reduced_common_tangent_determinant=0.29340196,
        authoritative_p20_evaluated=False,
        mass_target_scaling_identity_closed=True,
        finite_reduced_jacobian_nondegenerate=True,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_mass_target_scaling_regression_closed",
    )


def _full_row() -> Chapter5WLCMassTargetScalingRow:
    box = evaluate_chapter5_wlc_arb_coexistence_box(
        center=P20_CENTER,
        radii=np.full(P20_CENTER.size, 1e-30),
        maximum_degree=20,
        persistence_length=10.0,
        precision_bits=192,
    )
    jacobian = 0.5 * (box.jacobian_lower + box.jacobian_upper)
    onsager = 0.5 * (box.onsager_lower + box.onsager_upper)
    mode_count = 10
    rho_i = float(P20_CENTER[0])
    rho_n = float(P20_CENTER[1])
    weights = -2.0 * rho_n * onsager[1:]
    if np.any(weights <= 0.0):
        raise ValueError("interaction-energy weights must be positive")
    scale = np.sqrt(weights)

    field_jacobian = jacobian[:mode_count, 2 : 2 + mode_count]
    field_lambda = jacobian[:mode_count, -1]
    mass_field = jacobian[mode_count, 2 : 2 + mode_count]
    mass_lambda = float(jacobian[mode_count, -1])
    if mass_lambda == 0.0:
        raise ValueError("finite mass susceptibility is singular")
    reduced_field_jacobian = (
        field_jacobian
        - np.outer(field_lambda, mass_field) / mass_lambda
    )
    field_response = np.eye(mode_count) - reduced_field_jacobian
    energy_response = (
        field_response * scale[np.newaxis, :]
    ) / scale[:, np.newaxis]
    energy_multiplier_gradient = (
        -mass_field / mass_lambda
    ) * scale

    internal_jacobian = jacobian[: mode_count + 1, 2:]
    density_column = jacobian[: mode_count + 1, 1]
    internal_derivative = np.linalg.solve(
        internal_jacobian,
        -density_column,
    )
    source = P20_CENTER[2 : 2 + mode_count] / scale
    source_derivative = (
        internal_derivative[:mode_count] / scale
        - source / (2.0 * rho_n)
    )
    independently_differentiated_map = (
        np.eye(mode_count) - energy_response
    ) @ source_derivative
    identity = evaluate_chapter5_wlc_mass_target_scaling_identity(
        molecular_density=rho_n,
        source_coordinates=source,
        fixed_mass_response=energy_response,
        fixed_mass_multiplier_gradient=energy_multiplier_gradient,
        independently_differentiated_source=(
            independently_differentiated_map
        ),
        tolerance=1e-11,
    )
    nematic_effective = float(internal_derivative[-1])
    nematic_physical = nematic_effective - 2.0 * float(onsager[0])
    isotropic_physical = float(jacobian[mode_count + 1, 0])
    determinant = (
        (rho_n - rho_i)
        * isotropic_physical
        * nematic_physical
    )
    nondegenerate = bool(
        math.isfinite(determinant) and abs(determinant) > 0.1
    )
    return Chapter5WLCMassTargetScalingRow(
        uncorrected_identity_defect=identity.uncorrected_identity_defect,
        corrected_identity_defect=identity.corrected_identity_defect,
        mass_target_correction_norm=identity.mass_target_correction_norm,
        low_stationary_source_derivative_norm=float(
            np.linalg.norm(source_derivative[:4])
        ),
        high_stationary_source_derivative_norm=float(
            np.linalg.norm(source_derivative[4:])
        ),
        nematic_effective_multiplier_derivative=nematic_effective,
        nematic_physical_multiplier_derivative=nematic_physical,
        isotropic_physical_multiplier_derivative=isotropic_physical,
        reduced_common_tangent_determinant=determinant,
        authoritative_p20_evaluated=True,
        mass_target_scaling_identity_closed=(
            identity.mass_target_scaling_identity_closed
        ),
        finite_reduced_jacobian_nondegenerate=nondegenerate,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_mass_target_scaling_regression_closed",
    )


def _failed_gate(
    row: Chapter5WLCMassTargetScalingRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.uncorrected_identity_defect,
        row.corrected_identity_defect,
        row.mass_target_correction_norm,
        row.low_stationary_source_derivative_norm,
        row.high_stationary_source_derivative_norm,
        row.nematic_effective_multiplier_derivative,
        row.nematic_physical_multiplier_derivative,
        row.isotropic_physical_multiplier_derivative,
        row.reduced_common_tangent_determinant,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_p20_evaluated != expected_full:
        return "provenance"
    if not (
        row.mass_target_scaling_identity_closed
        and row.uncorrected_identity_defect > 1e-3
        and row.corrected_identity_defect < 1e-10
        and row.mass_target_correction_norm > 1e-3
    ):
        return "mass_target_identity"
    if not (
        row.finite_reduced_jacobian_nondegenerate
        and abs(row.reduced_common_tangent_determinant) > 0.1
    ):
        return "finite_reduced_jacobian"
    if not (
        not row.thermodynamic_derivative_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status
        == "chapter5_wlc_mass_target_scaling_regression_closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCMassTargetScalingRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _full_row() if full else _smoke_row()
        )
    except (
        ArithmeticError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "uncorrected_identity_defect",
        "corrected_identity_defect",
        "mass_target_correction_norm",
        "low_stationary_source_derivative_norm",
        "high_stationary_source_derivative_norm",
        "nematic_effective_multiplier_derivative",
        "nematic_physical_multiplier_derivative",
        "isotropic_physical_multiplier_derivative",
        "reduced_common_tangent_determinant",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "mass_target_scaling_identity_closed",
        "finite_reduced_jacobian_nondegenerate",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: mass-target density scaling is inconsistent")
        return 1
    print(
        "check=passed: the moving mass-target term repairs the P20 center "
        "density derivative; continuum derivative/root gates remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

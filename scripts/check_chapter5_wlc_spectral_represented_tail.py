#!/usr/bin/env python3
"""Certify the exact-center infinite P22--P400 spectral remainder."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_center_semigroup,
    certify_chapter5_wlc_p20_h4_center_remote_tail,
)
from chromonic.chapter5_wlc_p20_relative_tail import (
    evaluate_chapter5_wlc_p20_h4_tail_target,
)
from chromonic.chapter5_wlc_spectral_represented_tail import (
    certify_chapter5_wlc_complete_center_residual,
    certify_chapter5_wlc_spectral_represented_tail,
)

try:
    from scripts.check_chapter5_wlc_continuum_coexistence_bridge import (
        BASELINE_L10_P20_CENTER,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_continuum_coexistence_bridge import (
        BASELINE_L10_P20_CENTER,
    )


@dataclass(frozen=True)
class Chapter5WLCSpectralRepresentedTailRow:
    source_projection_remainder_upper: float
    remainder_spectral_gap_lower: float
    molecular_density_lower: float
    leading_trial_energy_upper: float
    leading_kernel_correction_energy_upper: float
    spectral_remainder_energy_upper: float
    exact_represented_energy_upper: float
    remote_energy_tail_upper: float
    low_preconditioned_residual_upper: float
    retained_high_residual_upper: float
    complete_center_high_residual_upper: float
    required_high_residual_upper: float
    authoritative_source_evaluated: bool
    exact_leading_components_enclosed: bool
    spectral_remainder_enclosed: bool
    infinite_represented_tail_enclosed: bool
    center_high_residual_sufficient: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_row() -> Chapter5WLCSpectralRepresentedTailRow:
    return Chapter5WLCSpectralRepresentedTailRow(
        source_projection_remainder_upper=5.6e-14,
        remainder_spectral_gap_lower=8.7,
        molecular_density_lower=2.36,
        leading_trial_energy_upper=5.6e-8,
        leading_kernel_correction_energy_upper=5e-13,
        spectral_remainder_energy_upper=2.5e-8,
        exact_represented_energy_upper=8.1e-8,
        remote_energy_tail_upper=5.77e-7,
        low_preconditioned_residual_upper=3.2e-8,
        retained_high_residual_upper=1.0e-8,
        complete_center_high_residual_upper=6.58e-7,
        required_high_residual_upper=6.96e-7,
        authoritative_source_evaluated=False,
        exact_leading_components_enclosed=True,
        spectral_remainder_enclosed=True,
        infinite_represented_tail_enclosed=True,
        center_high_residual_sufficient=True,
        source_rectangle_transferred=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_spectral_represented_tail_enclosed",
    )


@lru_cache(maxsize=1)
def _full_certificates():
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    degrees = np.arange(0, 402, 2, dtype=float)
    modes = np.exp(-0.08 * degrees)
    modes[0] = 1.0
    required = 6.95015820249124e-7
    target = evaluate_chapter5_wlc_p20_h4_tail_target(
        represented_maximum_degree=400,
        normalized_segment_modes=modes,
        molecular_density=float(center[1]),
        angular_excluded_scale=1.0,
        required_energy_residual_upper=required,
        annealed_tail_gap=0.37001503748497644,
        activity_prefactor=1.0,
    )
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=(
            target.semigroup_h4_prefactor_ceiling_lower
        ),
        spectral_component_count=10,
    )
    remote = certify_chapter5_wlc_p20_h4_center_remote_tail(
        target=target,
        semigroup=semigroup,
    )
    result = certify_chapter5_wlc_spectral_represented_tail(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        molecular_density=float(center[1]),
        retained_maximum_degree=20,
        represented_maximum_degree=400,
        semigroup=semigroup,
        remote_tail=remote,
        required_high_residual_upper=required,
        precision_bits=128,
    )
    complete = certify_chapter5_wlc_complete_center_residual(
        field_coefficients=center[2:12],
        molecular_density=float(center[1]),
        spectral_tail=result,
    )
    return result, complete


def _full_row() -> Chapter5WLCSpectralRepresentedTailRow:
    result, complete = _full_certificates()
    return Chapter5WLCSpectralRepresentedTailRow(
        source_projection_remainder_upper=(
            result.source_projection_remainder_upper
        ),
        remainder_spectral_gap_lower=result.remainder_spectral_gap_lower,
        molecular_density_lower=result.molecular_density_lower,
        leading_trial_energy_upper=result.leading_trial_energy_upper,
        leading_kernel_correction_energy_upper=(
            result.leading_kernel_correction_energy_upper
        ),
        spectral_remainder_energy_upper=(
            result.spectral_remainder_energy_upper
        ),
        exact_represented_energy_upper=(
            result.exact_represented_energy_upper
        ),
        remote_energy_tail_upper=result.remote_energy_tail_upper,
        low_preconditioned_residual_upper=(
            complete.low_preconditioned_residual_upper
        ),
        retained_high_residual_upper=(
            complete.retained_high_residual_upper
        ),
        complete_center_high_residual_upper=(
            complete.complete_high_residual_upper
        ),
        required_high_residual_upper=result.required_high_residual_upper,
        authoritative_source_evaluated=True,
        exact_leading_components_enclosed=(
            result.exact_leading_components_enclosed
        ),
        spectral_remainder_enclosed=result.spectral_remainder_enclosed,
        infinite_represented_tail_enclosed=(
            result.infinite_represented_tail_enclosed
        ),
        center_high_residual_sufficient=(
            result.center_high_residual_sufficient
        ),
        source_rectangle_transferred=result.source_rectangle_transferred,
        thermodynamic_derivative_transfer=(
            result.thermodynamic_derivative_transfer
        ),
        joint_interval_newton=result.joint_interval_newton,
        continuous_coexistence_root_certified=(
            result.continuous_coexistence_root_certified
        ),
        status=result.status,
    )


def _evaluate_row(*, full: bool) -> Chapter5WLCSpectralRepresentedTailRow:
    return _full_row() if full else _smoke_row()


def _failed_gate(
    row: Chapter5WLCSpectralRepresentedTailRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.source_projection_remainder_upper,
        row.remainder_spectral_gap_lower,
        row.molecular_density_lower,
        row.leading_trial_energy_upper,
        row.leading_kernel_correction_energy_upper,
        row.spectral_remainder_energy_upper,
        row.exact_represented_energy_upper,
        row.remote_energy_tail_upper,
        row.low_preconditioned_residual_upper,
        row.retained_high_residual_upper,
        row.complete_center_high_residual_upper,
        row.required_high_residual_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        0.0 <= row.source_projection_remainder_upper < 1e-12
        and row.remainder_spectral_gap_lower > 8.0
        and row.molecular_density_lower > 2.0
        and 0.0 < row.leading_trial_energy_upper < 6e-8
        and 0.0 <= row.leading_kernel_correction_energy_upper < 1e-9
        and 0.0 < row.spectral_remainder_energy_upper < 3e-8
        and row.leading_trial_energy_upper
        < row.exact_represented_energy_upper
        < 9e-8
        and 0.0 < row.low_preconditioned_residual_upper < 5e-8
        and 0.0 < row.retained_high_residual_upper < 2e-8
        and row.remote_energy_tail_upper
        < row.complete_center_high_residual_upper
        < row.required_high_residual_upper
    ):
        return "spectral_budget"
    if not (
        row.exact_leading_components_enclosed
        and row.spectral_remainder_enclosed
        and row.infinite_represented_tail_enclosed
        and row.center_high_residual_sufficient
        and not row.source_rectangle_transferred
        and not row.thermodynamic_derivative_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status == "chapter5_wlc_spectral_represented_tail_enclosed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCSpectralRepresentedTailRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else _evaluate_row(full=full)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: spectral represented-tail evidence unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "source_projection_remainder_upper",
        "remainder_spectral_gap_lower",
        "molecular_density_lower",
        "leading_trial_energy_upper",
        "leading_kernel_correction_energy_upper",
        "spectral_remainder_energy_upper",
        "exact_represented_energy_upper",
        "remote_energy_tail_upper",
        "low_preconditioned_residual_upper",
        "retained_high_residual_upper",
        "complete_center_high_residual_upper",
        "required_high_residual_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "exact_leading_components_enclosed",
        "spectral_remainder_enclosed",
        "infinite_represented_tail_enclosed",
        "center_high_residual_sufficient",
        "source_rectangle_transferred",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: spectral represented-tail claim is inconsistent")
        return 1
    print(
        "check=passed: the exact-center infinite represented and remote "
        "tails fit the multiplier residual ceiling; rectangle transfer "
        "and joint root remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

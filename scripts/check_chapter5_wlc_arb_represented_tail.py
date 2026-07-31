#!/usr/bin/env python3
"""Enclose the finite P22--P400 source residual with Arb arithmetic."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc_arb_represented_tail import (
    certify_chapter5_wlc_arb_finite_represented_tail,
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
class Chapter5WLCArbRepresentedTailRow:
    retained_maximum_degree: int
    represented_maximum_degree: int
    represented_mode_count: int
    finite_molecular_density_lower: float
    finite_molecular_density_upper: float
    prescribed_molecular_density: float
    density_center_error_upper: float
    mass_identity_defect_upper: float
    represented_energy_lower: float
    represented_energy_nearest: float
    represented_energy_upper: float
    authoritative_source_evaluated: bool
    exact_gaunt_enclosed: bool
    finite_galerkin_residual_enclosed: bool
    infinite_galerkin_transfer_enclosed: bool
    represented_interval_enclosed: bool
    multiplier_precision_sufficient: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_row(*, full: bool) -> Chapter5WLCArbRepresentedTailRow:
    if full:
        center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
        field = center[2:12]
        multiplier = float(center[-1])
        density = float(center[1])
        retained = 20
        represented = 400
    else:
        field = np.asarray([-0.42, -0.031], dtype=float)
        multiplier = 1.18
        density = 2.0
        retained = 4
        represented = 20
    result = certify_chapter5_wlc_arb_finite_represented_tail(
        field_coefficients=field,
        persistence_length=10.0,
        lambda_effective=multiplier,
        molecular_density=density,
        retained_maximum_degree=retained,
        represented_maximum_degree=represented,
        precision_bits=96,
    )
    center_error = max(
        abs(result.finite_molecular_density_lower - density),
        abs(result.finite_molecular_density_upper - density),
    )
    return Chapter5WLCArbRepresentedTailRow(
        retained_maximum_degree=result.retained_maximum_degree,
        represented_maximum_degree=result.represented_maximum_degree,
        represented_mode_count=result.represented_mode_count,
        finite_molecular_density_lower=(
            result.finite_molecular_density_lower
        ),
        finite_molecular_density_upper=(
            result.finite_molecular_density_upper
        ),
        prescribed_molecular_density=result.prescribed_molecular_density,
        density_center_error_upper=center_error,
        mass_identity_defect_upper=result.mass_identity_defect_upper,
        represented_energy_lower=result.represented_energy_lower,
        represented_energy_nearest=result.represented_energy_nearest,
        represented_energy_upper=result.represented_energy_upper,
        authoritative_source_evaluated=full,
        exact_gaunt_enclosed=result.exact_gaunt_enclosed,
        finite_galerkin_residual_enclosed=(
            result.finite_galerkin_residual_enclosed
        ),
        infinite_galerkin_transfer_enclosed=(
            result.infinite_galerkin_transfer_enclosed
        ),
        represented_interval_enclosed=result.represented_interval_enclosed,
        multiplier_precision_sufficient=(
            result.multiplier_precision_sufficient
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


def _failed_gate(
    row: Chapter5WLCArbRepresentedTailRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.finite_molecular_density_lower,
        row.finite_molecular_density_upper,
        row.prescribed_molecular_density,
        row.density_center_error_upper,
        row.mass_identity_defect_upper,
        row.represented_energy_lower,
        row.represented_energy_nearest,
        row.represented_energy_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        row.retained_maximum_degree > 0
        and row.represented_maximum_degree
        > row.retained_maximum_degree
        and row.represented_mode_count
        == (
            row.represented_maximum_degree
            - row.retained_maximum_degree
        )
        // 2
        and row.finite_molecular_density_lower > 0.0
        and row.finite_molecular_density_lower
        <= row.finite_molecular_density_upper
        and row.mass_identity_defect_upper < 1e-9
        and 0.0
        <= row.represented_energy_lower
        <= row.represented_energy_nearest
        <= row.represented_energy_upper
    ):
        return "finite_galerkin_enclosure"
    if expected_full and not (
        row.retained_maximum_degree == 20
        and row.represented_maximum_degree == 400
        and row.represented_mode_count == 190
        and row.density_center_error_upper < 1e-10
        and 5.5e-8
        < row.represented_energy_lower
        <= row.represented_energy_upper
        < 5.7e-8
    ):
        return "authoritative_center"
    if not (
        row.exact_gaunt_enclosed
        and row.finite_galerkin_residual_enclosed
        and not row.infinite_galerkin_transfer_enclosed
        and not row.represented_interval_enclosed
        and not row.multiplier_precision_sufficient
        and not row.source_rectangle_transferred
        and not row.thermodynamic_derivative_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status == "chapter5_wlc_finite_galerkin_tail_enclosed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCArbRepresentedTailRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = (
            evaluator()
            if evaluator is not None
            else _evaluate_row(full=full)
        )
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: finite Arb represented-tail evidence unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "retained_maximum_degree",
        "represented_maximum_degree",
        "represented_mode_count",
    ):
        print(f"{name}={getattr(row, name)}")
    for name in (
        "finite_molecular_density_lower",
        "finite_molecular_density_upper",
        "prescribed_molecular_density",
        "density_center_error_upper",
        "mass_identity_defect_upper",
        "represented_energy_lower",
        "represented_energy_nearest",
        "represented_energy_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "authoritative_source_evaluated",
        "exact_gaunt_enclosed",
        "finite_galerkin_residual_enclosed",
        "infinite_galerkin_transfer_enclosed",
        "represented_interval_enclosed",
        "multiplier_precision_sufficient",
        "source_rectangle_transferred",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: finite Arb represented-tail claim is inconsistent")
        return 1
    print(
        "check=passed: the finite Galerkin represented tail is enclosed; "
        "infinite-Galerkin transfer and coexistence-root gates remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

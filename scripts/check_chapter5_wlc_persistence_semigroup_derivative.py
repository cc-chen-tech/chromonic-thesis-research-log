#!/usr/bin/env python3
"""Certify the exact-center P402+ log-persistence derivative tail."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_center_semigroup,
)
from chromonic.chapter5_wlc_persistence_semigroup_derivative import (
    certify_chapter5_wlc_center_persistence_semigroup_derivative,
)

try:
    from scripts.check_chapter5_wlc_arb_local_root import (
        BASELINE_L10_LOG_PERSISTENCE_TANGENT,
        BASELINE_L10_P20_CENTER,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_local_root import (
        BASELINE_L10_LOG_PERSISTENCE_TANGENT,
        BASELINE_L10_P20_CENTER,
    )


@dataclass(frozen=True)
class Chapter5WLCPersistenceSemigroupDerivativeRow:
    first_unretained_degree: int
    derivative_spectral_component_count: int
    derivative_remainder_gap_lower: float
    leading_leading_h2_prefactor_upper: float
    leading_source_remainder_h2_prefactor_upper: float
    projected_output_remainder_h2_prefactor_upper: float
    output_remainder_h2_prefactor_upper: float
    double_remainder_h2_prefactor_upper: float
    semigroup_derivative_h2_prefactor_upper: float
    remote_energy_derivative_upper: float
    required_remote_energy_derivative_upper: float
    unretained_energy_derivative_upper: float
    unretained_integrated_charge_upper: float
    exact_leading_direction_enclosed: bool
    spectral_remainder_enclosed: bool
    center_parameter_derivative_transfer: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter5WLCPersistenceSemigroupDerivativeRow:
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    tangent = np.asarray(BASELINE_L10_LOG_PERSISTENCE_TANGENT, dtype=float)
    common = dict(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=1328.95589227248,
    )
    base = certify_chapter5_wlc_h4_center_semigroup(**common)
    expansion = certify_chapter5_wlc_h4_center_semigroup(
        **common,
        spectral_component_count=10,
    )
    result = certify_chapter5_wlc_center_persistence_semigroup_derivative(
        field_coefficients=center[2:12],
        field_log_persistence_tangent=tangent[2:12],
        lambda_log_persistence_tangent=float(tangent[-1]),
        nematic_density_log_persistence_tangent=float(tangent[1]),
        persistence_length=10.0,
        molecular_density=float(center[1]),
        represented_maximum_degree=400,
        log_persistence_half_width=1e-5,
        semigroup=base,
        derivative_spectral_expansion=expansion,
        required_remote_energy_derivative_upper=0.005,
        precision_bits=128,
    )
    return Chapter5WLCPersistenceSemigroupDerivativeRow(
        first_unretained_degree=result.first_unretained_degree,
        derivative_spectral_component_count=(
            result.derivative_spectral_component_count
        ),
        derivative_remainder_gap_lower=result.derivative_remainder_gap_lower,
        leading_leading_h2_prefactor_upper=(
            result.leading_leading_h2_prefactor_upper
        ),
        leading_source_remainder_h2_prefactor_upper=(
            result.leading_source_remainder_h2_prefactor_upper
        ),
        projected_output_remainder_h2_prefactor_upper=(
            result.projected_output_remainder_h2_prefactor_upper
        ),
        output_remainder_h2_prefactor_upper=(
            result.output_remainder_h2_prefactor_upper
        ),
        double_remainder_h2_prefactor_upper=(
            result.double_remainder_h2_prefactor_upper
        ),
        semigroup_derivative_h2_prefactor_upper=(
            result.semigroup_derivative_h2_prefactor_upper
        ),
        remote_energy_derivative_upper=result.remote_energy_derivative_upper,
        required_remote_energy_derivative_upper=(
            result.required_remote_energy_derivative_upper
        ),
        unretained_energy_derivative_upper=(
            result.unretained_energy_derivative_upper
        ),
        unretained_integrated_charge_upper=math.nextafter(
            result.unretained_energy_derivative_upper
            * result.log_persistence_half_width,
            math.inf,
        ),
        exact_leading_direction_enclosed=(
            result.exact_leading_direction_enclosed
        ),
        spectral_remainder_enclosed=result.spectral_remainder_enclosed,
        center_parameter_derivative_transfer=(
            result.center_parameter_derivative_transfer
        ),
        source_rectangle_transferred=result.source_rectangle_transferred,
        continuum_branch_tube_certified=(
            result.continuum_branch_tube_certified
        ),
        status=result.status,
    )


def _failed_gate(row: Chapter5WLCPersistenceSemigroupDerivativeRow) -> str | None:
    scalars = (
        row.derivative_remainder_gap_lower,
        row.leading_leading_h2_prefactor_upper,
        row.leading_source_remainder_h2_prefactor_upper,
        row.projected_output_remainder_h2_prefactor_upper,
        row.output_remainder_h2_prefactor_upper,
        row.double_remainder_h2_prefactor_upper,
        row.semigroup_derivative_h2_prefactor_upper,
        row.remote_energy_derivative_upper,
        row.required_remote_energy_derivative_upper,
        row.unretained_energy_derivative_upper,
        row.unretained_integrated_charge_upper,
    )
    if not all(math.isfinite(value) and value > 0.0 for value in scalars):
        return "finite_positive_bounds"
    if not (
        row.first_unretained_degree == 22
        and row.derivative_spectral_component_count == 10
        and row.derivative_remainder_gap_lower > 20.0
        and row.leading_leading_h2_prefactor_upper < 100.0
        and row.leading_source_remainder_h2_prefactor_upper < 2.0
        and row.projected_output_remainder_h2_prefactor_upper < 0.02
        and row.output_remainder_h2_prefactor_upper < 0.1
        and row.double_remainder_h2_prefactor_upper < 1e-6
        and row.semigroup_derivative_h2_prefactor_upper < 100.0
        and row.remote_energy_derivative_upper
        < row.required_remote_energy_derivative_upper
        and 20.0 < row.unretained_energy_derivative_upper < 30.0
        and row.unretained_integrated_charge_upper < 3e-4
    ):
        return "derivative_tail_budget"
    if not (
        row.exact_leading_direction_enclosed
        and row.spectral_remainder_enclosed
        and row.center_parameter_derivative_transfer
        and not row.source_rectangle_transferred
        and not row.continuum_branch_tube_certified
        and row.status
        == "chapter5_wlc_center_persistence_derivative_enclosed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCPersistenceSemigroupDerivativeRow]
    | None = None,
) -> int:
    _arguments(argv)
    try:
        row = _evaluate_full_row() if evaluator is None else evaluator()
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: persistence derivative evidence unavailable")
        return 1
    for name in row.__dataclass_fields__:
        value = getattr(row, name)
        if isinstance(value, bool):
            print(f"{name}={str(value).lower()}")
        elif isinstance(value, float):
            print(f"{name}={value:.15g}")
        else:
            print(f"{name}={value}")
    failure = _failed_gate(row)
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: persistence derivative certificate is open")
        return 1
    print(
        "check=passed: the exact-center P402+ log-persistence derivative "
        "tail is enclosed; product-rectangle transfer remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Certify the P20-center all-time H4 semigroup and P402+ tail."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import (
    certify_chapter5_wlc_h4_center_semigroup,
    certify_chapter5_wlc_p20_h4_center_remote_tail,
)

try:
    from scripts.check_chapter5_wlc_continuum_coexistence_bridge import (
        BASELINE_L10_P20_CENTER,
    )
    from scripts import check_chapter5_wlc_p20_relative_tail as tail_checker
except ModuleNotFoundError:
    from check_chapter5_wlc_continuum_coexistence_bridge import (
        BASELINE_L10_P20_CENTER,
    )
    import check_chapter5_wlc_p20_relative_tail as tail_checker


@dataclass(frozen=True)
class Chapter5WLCH4SemigroupRow:
    tail_gap_lower: float
    finite_component_sum_upper: float
    analytic_component_tail_upper: float
    semigroup_h4_prefactor_upper: float
    required_semigroup_h4_prefactor_upper: float
    population_h4_graph_norm_upper: float
    remote_energy_tail_upper: float
    required_energy_residual_upper: float
    authoritative_source_evaluated: bool
    exact_gaunt_enclosed: bool
    leading_spectrum_isolated: bool
    high_energy_tail_enclosed: bool
    semigroup_h4_envelope_enclosed: bool
    source_center_remote_tail_enclosed: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_row(*, full: bool) -> Chapter5WLCH4SemigroupRow:
    tail_row = (
        tail_checker._evaluate_full_row()
        if full
        else tail_checker._evaluate_smoke_row()
    )
    target = tail_row.h4_target
    if target is None or not target.conditional_h4_route_feasible:
        raise ValueError("P20 H4 target is unavailable")
    center = np.asarray(BASELINE_L10_P20_CENTER, dtype=float)
    semigroup = certify_chapter5_wlc_h4_center_semigroup(
        field_coefficients=center[2:12],
        persistence_length=10.0,
        lambda_effective=float(center[-1]),
        required_semigroup_h4_prefactor_upper=(
            target.semigroup_h4_prefactor_ceiling_lower
        ),
    )
    remote = certify_chapter5_wlc_p20_h4_center_remote_tail(
        target=target,
        semigroup=semigroup,
    )
    return Chapter5WLCH4SemigroupRow(
        tail_gap_lower=semigroup.tail_gap_lower,
        finite_component_sum_upper=semigroup.finite_component_sum_upper,
        analytic_component_tail_upper=(
            semigroup.analytic_component_tail_upper
        ),
        semigroup_h4_prefactor_upper=(
            semigroup.semigroup_h4_prefactor_upper
        ),
        required_semigroup_h4_prefactor_upper=(
            semigroup.required_semigroup_h4_prefactor_upper
        ),
        population_h4_graph_norm_upper=(
            remote.population_h4_graph_norm_upper
        ),
        remote_energy_tail_upper=remote.remote_energy_tail_upper,
        required_energy_residual_upper=(
            target.required_energy_residual_upper
        ),
        authoritative_source_evaluated=full,
        exact_gaunt_enclosed=semigroup.exact_gaunt_enclosed,
        leading_spectrum_isolated=semigroup.leading_spectrum_isolated,
        high_energy_tail_enclosed=semigroup.high_energy_tail_enclosed,
        semigroup_h4_envelope_enclosed=(
            semigroup.semigroup_h4_envelope_enclosed
        ),
        source_center_remote_tail_enclosed=(
            remote.source_center_remote_tail_enclosed
        ),
        source_rectangle_transferred=remote.source_rectangle_transferred,
        thermodynamic_derivative_transfer=(
            remote.thermodynamic_derivative_transfer
        ),
        joint_interval_newton=remote.joint_interval_newton,
        continuous_coexistence_root_certified=(
            remote.continuous_coexistence_root_certified
        ),
        status=remote.status,
    )


def _failed_gate(
    row: Chapter5WLCH4SemigroupRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.tail_gap_lower,
        row.finite_component_sum_upper,
        row.analytic_component_tail_upper,
        row.semigroup_h4_prefactor_upper,
        row.required_semigroup_h4_prefactor_upper,
        row.population_h4_graph_norm_upper,
        row.remote_energy_tail_upper,
        row.required_energy_residual_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        row.tail_gap_lower > 0.0
        and 1200.0 < row.finite_component_sum_upper < 1220.0
        and 0.0 < row.analytic_component_tail_upper < 10.0
        and row.semigroup_h4_prefactor_upper
        < row.required_semigroup_h4_prefactor_upper
        and row.population_h4_graph_norm_upper > 0.0
        and 0.0
        < row.remote_energy_tail_upper
        < row.required_energy_residual_upper
    ):
        return "h4_envelope"
    if not (
        row.exact_gaunt_enclosed
        and row.leading_spectrum_isolated
        and row.high_energy_tail_enclosed
        and row.semigroup_h4_envelope_enclosed
        and row.source_center_remote_tail_enclosed
        and not row.source_rectangle_transferred
        and not row.thermodynamic_derivative_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status
        == "chapter5_wlc_p20_h4_center_remote_tail_enclosed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCH4SemigroupRow] | None = None,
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
        print("check=failed: H4 semigroup evidence unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "tail_gap_lower",
        "finite_component_sum_upper",
        "analytic_component_tail_upper",
        "semigroup_h4_prefactor_upper",
        "required_semigroup_h4_prefactor_upper",
        "population_h4_graph_norm_upper",
        "remote_energy_tail_upper",
        "required_energy_residual_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "exact_gaunt_enclosed",
        "leading_spectrum_isolated",
        "high_energy_tail_enclosed",
        "semigroup_h4_envelope_enclosed",
        "source_center_remote_tail_enclosed",
        "source_rectangle_transferred",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: H4 semigroup certificate is inconsistent")
        return 1
    print(
        "check=passed: the exact P20-center H4 semigroup and P402+ "
        "interaction tail are enclosed; source-rectangle transfer remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

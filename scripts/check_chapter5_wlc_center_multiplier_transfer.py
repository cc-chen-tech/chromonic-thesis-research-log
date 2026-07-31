#!/usr/bin/env python3
"""Consume the exact P20-center residual in the S24 two-block majorant."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from chromonic.chapter5_wlc_continuum_multiplier_budget import (
    evaluate_chapter5_wlc_continuum_multiplier_precision_budget,
)

try:
    from scripts import (
        check_chapter5_wlc_continuum_coexistence_bridge as bridge_checker,
    )
    from scripts import (
        check_chapter5_wlc_continuum_multiplier_budget as multiplier_checker,
    )
    from scripts import (
        check_chapter5_wlc_high_cubic_pilot as source_checker,
    )
    from scripts import (
        check_chapter5_wlc_source_density_interval as density_checker,
    )
    from scripts import (
        check_chapter5_wlc_spectral_represented_tail as spectral_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_continuum_coexistence_bridge as bridge_checker
    import check_chapter5_wlc_continuum_multiplier_budget as multiplier_checker
    import check_chapter5_wlc_high_cubic_pilot as source_checker
    import check_chapter5_wlc_source_density_interval as density_checker
    import check_chapter5_wlc_spectral_represented_tail as spectral_checker


@dataclass(frozen=True)
class Chapter5WLCCenterMultiplierTransferRow:
    low_preconditioned_residual_upper: float
    high_preconditioned_residual_upper: float
    low_displacement_upper: float
    high_displacement_upper: float
    current_multiplier_error_upper: float
    available_lambda_slack: float
    high_residual_ceiling_lower: float
    authoritative_source_evaluated: bool
    center_residual_enclosed: bool
    source_displacement_inside_certified_ball: bool
    center_multiplier_precision_sufficient: bool
    density_parameterized_multiplier_transfer: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _row_from_budget(
    budget,
    *,
    low_residual: float,
    high_residual: float,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCCenterMultiplierTransferRow:
    return Chapter5WLCCenterMultiplierTransferRow(
        low_preconditioned_residual_upper=low_residual,
        high_preconditioned_residual_upper=high_residual,
        low_displacement_upper=budget.current_displacement_upper[0],
        high_displacement_upper=budget.current_displacement_upper[1],
        current_multiplier_error_upper=(
            budget.current_multiplier_error_upper
        ),
        available_lambda_slack=budget.available_lambda_slack,
        high_residual_ceiling_lower=budget.high_residual_ceiling_lower,
        authoritative_source_evaluated=authoritative_source_evaluated,
        center_residual_enclosed=True,
        source_displacement_inside_certified_ball=(
            budget.source_displacement_inside_certified_ball
        ),
        center_multiplier_precision_sufficient=(
            budget.multiplier_precision_sufficient
        ),
        density_parameterized_multiplier_transfer=(
            budget.density_parameterized_multiplier_transfer
        ),
        thermodynamic_derivative_transfer=budget.thermodynamic_tail_transfer,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=budget.status,
    )


def _smoke_row() -> Chapter5WLCCenterMultiplierTransferRow:
    low_residual = 3.1e-8
    high_residual = 6.47e-7
    budget = evaluate_chapter5_wlc_continuum_multiplier_precision_budget(
        source_lambda=1.316724184184267,
        finite_lambda_interval=(
            1.3167241623616368 - 1e-6,
            1.3167241623616368 + 1e-6,
        ),
        source_majorant_matrix=np.asarray(
            [[0.18742454, 0.38015344], [0.16141623, 0.03978052]],
            dtype=float,
        ),
        source_preconditioned_residual=(low_residual, high_residual),
        proposed_source_radii=(0.001195, 0.001695),
        low_multiplier_lipschitz=1.15,
        high_generator_lipschitz=0.7072,
    )
    return _row_from_budget(
        budget,
        low_residual=low_residual,
        high_residual=high_residual,
        authoritative_source_evaluated=False,
    )


@lru_cache(maxsize=1)
def _full_row() -> Chapter5WLCCenterMultiplierTransferRow:
    _, complete = spectral_checker._full_certificates()
    density_row = density_checker._evaluate_full_row()
    source_tube = density_row.source_tube_certificate
    if source_tube is None or not source_tube.closed:
        raise ValueError("density-parameterized source tube is open")
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            density_checker.EVIDENCE_DENSITY_RADIUS
        )
    )
    if not comparison.closed:
        raise ValueError("source rectangle comparison is open")
    radii = source_tube.source_completion.radii_certificate
    root_box = bridge_checker._finite_root().root_box_enclosure
    lambda_center = float(root_box.center[-1])
    lambda_radius = float(root_box.radii[-1])
    _, _, low_lipschitz = multiplier_checker._low_multiplier_bounds()
    high_lipschitz = density_row.high_mass_multiplier_gradient_upper
    budget = evaluate_chapter5_wlc_continuum_multiplier_precision_budget(
        source_lambda=float(comparison.source.lambda_effective),
        finite_lambda_interval=(
            math.nextafter(lambda_center - lambda_radius, -math.inf),
            math.nextafter(lambda_center + lambda_radius, math.inf),
        ),
        source_majorant_matrix=radii.majorant_matrix,
        source_preconditioned_residual=(
            complete.low_preconditioned_residual_upper,
            complete.complete_high_residual_upper,
        ),
        proposed_source_radii=radii.proposed_radius_vector,
        low_multiplier_lipschitz=low_lipschitz,
        high_generator_lipschitz=high_lipschitz,
    )
    return _row_from_budget(
        budget,
        low_residual=complete.low_preconditioned_residual_upper,
        high_residual=complete.complete_high_residual_upper,
        authoritative_source_evaluated=True,
    )


def _evaluate_row(*, full: bool) -> Chapter5WLCCenterMultiplierTransferRow:
    return _full_row() if full else _smoke_row()


def _failed_gate(
    row: Chapter5WLCCenterMultiplierTransferRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.low_preconditioned_residual_upper,
        row.high_preconditioned_residual_upper,
        row.low_displacement_upper,
        row.high_displacement_upper,
        row.current_multiplier_error_upper,
        row.available_lambda_slack,
        row.high_residual_ceiling_lower,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        0.0 < row.low_preconditioned_residual_upper < 5e-8
        and 0.0 < row.high_preconditioned_residual_upper < 7e-7
        and 0.0 < row.low_displacement_upper < 0.001195
        and 0.0 < row.high_displacement_upper < 0.001695
        and row.current_multiplier_error_upper
        < row.available_lambda_slack
        and row.high_preconditioned_residual_upper
        < row.high_residual_ceiling_lower
    ):
        return "multiplier_budget"
    if not (
        row.center_residual_enclosed
        and row.source_displacement_inside_certified_ball
        and row.center_multiplier_precision_sufficient
        and not row.density_parameterized_multiplier_transfer
        and not row.thermodynamic_derivative_transfer
        and not row.joint_interval_newton
        and not row.continuous_coexistence_root_certified
        and row.status
        == "chapter5_wlc_continuum_multiplier_budget_sufficient"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCCenterMultiplierTransferRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else _evaluate_row(full=full)
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: center multiplier transfer unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "low_preconditioned_residual_upper",
        "high_preconditioned_residual_upper",
        "low_displacement_upper",
        "high_displacement_upper",
        "current_multiplier_error_upper",
        "available_lambda_slack",
        "high_residual_ceiling_lower",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "center_residual_enclosed",
        "source_displacement_inside_certified_ball",
        "center_multiplier_precision_sufficient",
        "density_parameterized_multiplier_transfer",
        "thermodynamic_derivative_transfer",
        "joint_interval_newton",
        "continuous_coexistence_root_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: center multiplier transfer is inconsistent")
        return 1
    print(
        "check=passed: the exact P20-center source and multiplier fit the "
        "certified S24 rectangle; density/derivative/root gates remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

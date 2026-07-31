#!/usr/bin/env python3
"""Audit whether the current continuum source tail resolves P20 lambda."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math

import numpy as np

from chromonic.chapter5_wlc_continuum_multiplier_budget import (
    evaluate_chapter5_wlc_continuum_multiplier_precision_budget,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
)

try:
    from scripts import (
        check_chapter5_wlc_continuum_coexistence_bridge as bridge_checker,
    )
    from scripts import (
        check_chapter5_wlc_high_cubic_pilot as source_checker,
    )
    from scripts import (
        check_chapter5_wlc_source_density_interval as density_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_continuum_coexistence_bridge as bridge_checker
    import check_chapter5_wlc_high_cubic_pilot as source_checker
    import check_chapter5_wlc_source_density_interval as density_checker


@dataclass(frozen=True)
class Chapter5WLCContinuumMultiplierBudgetRow:
    available_lambda_slack: float
    current_multiplier_error_upper: float
    current_high_residual: float
    high_residual_ceiling_lower: float
    certified_bound_reduction_factor: float
    low_multiplier_affine_norm: float
    low_multiplier_remainder_frobenius_upper: float
    low_multiplier_lipschitz: float
    high_generator_lipschitz: float
    authoritative_source_evaluated: bool
    source_displacement_inside_certified_ball: bool
    multiplier_budget_audited: bool
    multiplier_precision_sufficient: bool
    density_parameterized_multiplier_transfer: bool
    thermodynamic_tail_transfer: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _sqrt_fraction_upper(value: Fraction) -> float:
    if value <= 0:
        raise ValueError("squared Lipschitz constant must be positive")
    result = math.sqrt(float(value))
    if Fraction.from_float(result) ** 2 < value:
        result = math.nextafter(result, math.inf)
    return math.nextafter(result, math.inf)


@lru_cache(maxsize=1)
def _low_multiplier_bounds() -> tuple[float, float, float]:
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            density_checker.EVIDENCE_DENSITY_RADIUS
        )
    )
    context = comparison.context
    cell = evaluate_chapter6_arb_p2468_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=source_checker.CHAPTER5_HIGH_CUBIC_LOW_CUBE,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=0.006,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=source_checker.CHAPTER5_HIGH_CUBIC_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=source_checker.CHAPTER5_HIGH_CUBIC_PRECISION_BITS,
        generator_entrywise_radius=comparison.high_base_entrywise_radius,
        additional_generator_norm_uncertainty=(
            comparison.high_base_norm_uncertainty
            + comparison.source_tail_linf_upper
        ),
        target_molecular_density_radius=(
            density_checker.EVIDENCE_DENSITY_RADIUS
        ),
    )
    if not cell.closed:
        raise ValueError("full density-source multiplier cell is open")
    slope_squared = sum(
        (
            Fraction.from_float(float(value)) ** 2
            for value in context.affine_multiplier_slopes
        ),
        Fraction(0),
    )
    affine = _sqrt_fraction_upper(slope_squared)
    remainder = float(cell.multiplier_derivative_frobenius_upper[0])
    if not math.isfinite(remainder) or remainder < 0.0:
        raise ValueError("multiplier remainder derivative is invalid")
    total = math.nextafter(affine + remainder, math.inf)
    return affine, remainder, total


def _high_generator_lipschitz(comparison: object) -> float:
    squared = float(
        comparison.high_tail_targets.high_generator_square_sum_upper
    )
    if not math.isfinite(squared) or squared <= 0.0:
        raise ValueError("source high generator square sum is invalid")
    return math.nextafter(math.sqrt(squared), math.inf)


def _row_from_budget(
    budget,
    *,
    low_multiplier_affine_norm: float,
    low_multiplier_remainder_frobenius_upper: float,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCContinuumMultiplierBudgetRow:
    return Chapter5WLCContinuumMultiplierBudgetRow(
        available_lambda_slack=budget.available_lambda_slack,
        current_multiplier_error_upper=(
            budget.current_multiplier_error_upper
        ),
        current_high_residual=budget.current_high_residual,
        high_residual_ceiling_lower=budget.high_residual_ceiling_lower,
        certified_bound_reduction_factor=(
            budget.certified_bound_reduction_factor
        ),
        low_multiplier_affine_norm=low_multiplier_affine_norm,
        low_multiplier_remainder_frobenius_upper=(
            low_multiplier_remainder_frobenius_upper
        ),
        low_multiplier_lipschitz=budget.low_multiplier_lipschitz,
        high_generator_lipschitz=budget.high_generator_lipschitz,
        authoritative_source_evaluated=authoritative_source_evaluated,
        source_displacement_inside_certified_ball=(
            budget.source_displacement_inside_certified_ball
        ),
        multiplier_budget_audited=budget.audited,
        multiplier_precision_sufficient=(
            budget.multiplier_precision_sufficient
        ),
        density_parameterized_multiplier_transfer=(
            budget.density_parameterized_multiplier_transfer
        ),
        thermodynamic_tail_transfer=budget.thermodynamic_tail_transfer,
        status=budget.status,
    )


def _evaluate_smoke_row() -> Chapter5WLCContinuumMultiplierBudgetRow:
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
        source_preconditioned_residual=(
            1.49654416e-11,
            0.0011068426946597189,
        ),
        proposed_source_radii=(0.001195, 0.001695),
        low_multiplier_lipschitz=2.0,
        high_generator_lipschitz=0.5,
    )
    return _row_from_budget(
        budget,
        low_multiplier_affine_norm=1.9,
        low_multiplier_remainder_frobenius_upper=0.1,
        authoritative_source_evaluated=False,
    )


def _evaluate_full_row() -> Chapter5WLCContinuumMultiplierBudgetRow:
    density_row = density_checker._evaluate_full_row()
    if (
        density_row.source_tube_certificate is None
        or not density_row.source_tube_certificate.closed
    ):
        raise ValueError("density-parameterized source tube is open")
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            density_checker.EVIDENCE_DENSITY_RADIUS
        )
    )
    if not comparison.closed:
        raise ValueError("source rectangle comparison is open")
    source_tube = density_row.source_tube_certificate
    radii = source_tube.source_completion.radii_certificate
    finite_root = bridge_checker._finite_root()
    root_box = finite_root.root_box_enclosure
    lambda_center = float(root_box.center[-1])
    lambda_radius = float(root_box.radii[-1])
    low_affine = density_row.low_mass_multiplier_affine_norm
    low_remainder = density_row.low_mass_multiplier_remainder_upper
    low_total = density_row.low_mass_multiplier_gradient_upper
    budget = evaluate_chapter5_wlc_continuum_multiplier_precision_budget(
        source_lambda=float(comparison.source.lambda_effective),
        finite_lambda_interval=(
            math.nextafter(lambda_center - lambda_radius, -math.inf),
            math.nextafter(lambda_center + lambda_radius, math.inf),
        ),
        source_majorant_matrix=radii.majorant_matrix,
        source_preconditioned_residual=(
            radii.preconditioned_residual_vector
        ),
        proposed_source_radii=radii.proposed_radius_vector,
        low_multiplier_lipschitz=low_total,
        high_generator_lipschitz=(
            density_row.high_mass_multiplier_gradient_upper
        ),
    )
    return _row_from_budget(
        budget,
        low_multiplier_affine_norm=low_affine,
        low_multiplier_remainder_frobenius_upper=low_remainder,
        authoritative_source_evaluated=True,
    )


def _failed_gate(
    row: Chapter5WLCContinuumMultiplierBudgetRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.available_lambda_slack,
        row.current_multiplier_error_upper,
        row.current_high_residual,
        row.high_residual_ceiling_lower,
        row.certified_bound_reduction_factor,
        row.low_multiplier_affine_norm,
        row.low_multiplier_remainder_frobenius_upper,
        row.low_multiplier_lipschitz,
        row.high_generator_lipschitz,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        row.multiplier_budget_audited
        and row.source_displacement_inside_certified_ball
        and row.available_lambda_slack > 0.0
        and row.current_multiplier_error_upper > row.available_lambda_slack
        and 0.0
        < row.high_residual_ceiling_lower
        < row.current_high_residual
        and row.certified_bound_reduction_factor > 1.0
        and row.low_multiplier_affine_norm > 0.0
        and row.low_multiplier_remainder_frobenius_upper >= 0.0
        and row.low_multiplier_lipschitz
        >= (
            row.low_multiplier_affine_norm
            + row.low_multiplier_remainder_frobenius_upper
        )
        and row.high_generator_lipschitz > 0.0
    ):
        return "precision_budget"
    if not (
        not row.multiplier_precision_sufficient
        and not row.density_parameterized_multiplier_transfer
        and not row.thermodynamic_tail_transfer
        and row.status
        == "chapter5_wlc_continuum_multiplier_budget_insufficient"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], Chapter5WLCContinuumMultiplierBudgetRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row() if full else _evaluate_smoke_row()
        )
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: continuum multiplier budget unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "available_lambda_slack",
        "current_multiplier_error_upper",
        "current_high_residual",
        "high_residual_ceiling_lower",
        "certified_bound_reduction_factor",
        "low_multiplier_affine_norm",
        "low_multiplier_remainder_frobenius_upper",
        "low_multiplier_lipschitz",
        "high_generator_lipschitz",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "source_displacement_inside_certified_ball",
        "multiplier_budget_audited",
        "multiplier_precision_sufficient",
        "density_parameterized_multiplier_transfer",
        "thermodynamic_tail_transfer",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: continuum multiplier budget is inconsistent")
        return 1
    print(
        "check=passed: current source tail is quantitatively insufficient "
        "for the P20 multiplier slack; thermodynamic transfer remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

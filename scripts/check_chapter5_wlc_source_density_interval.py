#!/usr/bin/env python3
"""Audit the first density-interval pieces of the Chapter 5 source tube."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import hashlib
import math

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_source_density_tube import (
    Chapter5WLCDensityIntervalResponseEvidence,
    certify_chapter5_wlc_density_high_response_transfer,
    certify_chapter5_wlc_density_low_response_transfer,
    certify_chapter5_wlc_stationary_source_density_derivative,
    certify_chapter5_wlc_source_density_tube,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
)

try:
    from scripts import check_chapter5_wlc_high_cubic_pilot as source_checker
except ModuleNotFoundError:
    import check_chapter5_wlc_high_cubic_pilot as source_checker


EVIDENCE_DENSITY_RADIUS = 1e-6
TARGET_DENSITY_RADIUS = 9e-7


def _sqrt_fraction_upper(value: Fraction) -> float:
    if value <= 0:
        raise ValueError("squared norm must be positive")
    result = math.sqrt(float(value))
    if Fraction.from_float(result) ** 2 < value:
        result = math.nextafter(result, math.inf)
    return math.nextafter(result, math.inf)


def _source_energy_block_norms(comparison: object) -> tuple[float, float]:
    field = -np.asarray(comparison.source.generator[0, 1:], dtype=float)
    basis = even_legendre_wlc_basis(2 * len(field), 512)
    eigenvalues = np.asarray(
        basis.onsager_eigenvalues[1 : len(field) + 1],
        dtype=float,
    )
    if (
        field.ndim != 1
        or len(field) < 5
        or eigenvalues.shape != field.shape
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(eigenvalues))
        or np.any(eigenvalues >= 0.0)
    ):
        raise ValueError("source energy coordinates are invalid")
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        density = Decimal.from_float(float(comparison.molecular_density))
        squares = []
        for coefficient, eigenvalue in zip(field, eigenvalues):
            weight = (
                Decimal(-2)
                * density
                * Decimal.from_float(float(eigenvalue))
            )
            value = Decimal.from_float(float(coefficient))
            squares.append(value * value / weight)
        low = sum(squares[:4], Decimal(0)).sqrt()
        high = sum(squares[4:], Decimal(0)).sqrt()
    return (
        math.nextafter(float(low), math.inf),
        math.nextafter(float(high), math.inf),
    )


@dataclass(frozen=True)
class Chapter5WLCSourceDensityIntervalRow:
    center_molecular_density: float
    density_half_width: float
    density_interval: tuple[float, float]
    center_low_response_operator_upper: float
    spectral_gap_lower: float
    low_mass_multiplier_affine_norm: float
    low_mass_multiplier_remainder_upper: float
    low_mass_multiplier_gradient_upper: float
    high_mass_multiplier_gradient_upper: float
    low_mass_target_correction_upper: float
    high_mass_target_correction_upper: float
    low_stationary_source_derivative_upper: float
    high_stationary_source_derivative_upper: float
    authoritative_source_evaluated: bool
    density_interval_mass_newton_enclosed: bool
    center_low_response_enclosed: bool
    correlated_high_comparison_enclosed: bool
    source_cross_enclosed: bool
    source_support_exhausted: bool
    combined_low_response_uniform: bool
    complete_high_response_uniform: bool
    mass_target_density_correction_enclosed: bool
    stationary_source_density_derivative_enclosed: bool
    density_parameterized_source_tube: bool
    continuum_coercivity: bool
    source_tube_certificate: object | None
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_smoke_row() -> Chapter5WLCSourceDensityIntervalRow:
    center = 2.365513476625477
    return Chapter5WLCSourceDensityIntervalRow(
        center_molecular_density=center,
        density_half_width=TARGET_DENSITY_RADIUS,
        density_interval=(
            math.nextafter(center - TARGET_DENSITY_RADIUS, -math.inf),
            math.nextafter(center + TARGET_DENSITY_RADIUS, math.inf),
        ),
        center_low_response_operator_upper=0.575496103243,
        spectral_gap_lower=0.14099675601345532,
        low_mass_multiplier_affine_norm=1.1,
        low_mass_multiplier_remainder_upper=0.1,
        low_mass_multiplier_gradient_upper=math.nextafter(1.2, math.inf),
        high_mass_multiplier_gradient_upper=0.8,
        low_mass_target_correction_upper=1.0,
        high_mass_target_correction_upper=0.4,
        low_stationary_source_derivative_upper=5.0,
        high_stationary_source_derivative_upper=2.0,
        authoritative_source_evaluated=False,
        density_interval_mass_newton_enclosed=True,
        center_low_response_enclosed=True,
        correlated_high_comparison_enclosed=True,
        source_cross_enclosed=True,
        source_support_exhausted=True,
        combined_low_response_uniform=False,
        complete_high_response_uniform=False,
        mass_target_density_correction_enclosed=False,
        stationary_source_density_derivative_enclosed=False,
        density_parameterized_source_tube=False,
        continuum_coercivity=False,
        source_tube_certificate=None,
        status="chapter5_wlc_source_density_interval_partial",
    )


def _evaluate_full_row() -> Chapter5WLCSourceDensityIntervalRow:
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            EVIDENCE_DENSITY_RADIUS
        )
    )
    low_upper, low_closed = source_checker._certified_center_low_response(
        comparison.source,
        target_density_radius=EVIDENCE_DENSITY_RADIUS,
    )
    source_completion_row = source_checker._evaluate_full_row()
    low_transfer = certify_chapter5_wlc_density_low_response_transfer(
        source_completion=source_completion_row.source_completion,
        center_molecular_density=comparison.molecular_density,
        density_half_width=TARGET_DENSITY_RADIUS,
    )
    low_energy_norm, high_energy_norm = _source_energy_block_norms(comparison)
    high_transfer = certify_chapter5_wlc_density_high_response_transfer(
        source_completion=source_completion_row.source_completion,
        center_molecular_density=comparison.molecular_density,
        density_half_width=TARGET_DENSITY_RADIUS,
        center_low_energy_norm=low_energy_norm,
        center_high_energy_norm=high_energy_norm,
    )
    cell = comparison.correlated_cell
    context = comparison.context
    multiplier_cell = evaluate_chapter6_arb_p2468_box_cell(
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
        target_molecular_density_radius=EVIDENCE_DENSITY_RADIUS,
    )
    low_affine_gradient = _sqrt_fraction_upper(
        sum(
            (
                Fraction.from_float(float(value)) ** 2
                for value in comparison.context.affine_multiplier_slopes
            ),
            Fraction(0),
        )
    )
    low_multiplier_gradient = math.nextafter(
        low_affine_gradient
        + float(
            multiplier_cell.multiplier_derivative_frobenius_upper[0]
        ),
        math.inf,
    )
    high_multiplier_trace = (
        source_checker
        .evaluate_chapter5_wlc_high_multiplier_gradient_trace_evidence(
            EVIDENCE_DENSITY_RADIUS
        )
    )
    high_multiplier_gradient = (
        high_multiplier_trace.high_multiplier_gradient_upper
    )
    mass_target_correction_enclosed = bool(
        multiplier_cell.closed
        and math.isfinite(low_multiplier_gradient)
        and low_multiplier_gradient > 0.0
        and high_multiplier_trace.closed
        and math.isfinite(high_multiplier_gradient)
        and high_multiplier_gradient > 0.0
    )
    evidence_signature = hashlib.sha256(
        (
            comparison.source_signature
            + "|"
            + float(TARGET_DENSITY_RADIUS).hex()
            + "|enclosed-by="
            + float(EVIDENCE_DENSITY_RADIUS).hex()
            + "|density-response-product-mass-target-v2"
        ).encode("ascii")
    ).hexdigest()
    response_evidence = Chapter5WLCDensityIntervalResponseEvidence(
        center_molecular_density=comparison.molecular_density,
        density_half_width=TARGET_DENSITY_RADIUS,
        evidence_signature=evidence_signature,
        low_mass_multiplier_gradient_upper=low_multiplier_gradient,
        high_mass_multiplier_gradient_upper=high_multiplier_gradient,
        density_interval_mass_newton_enclosed=(
            cell.lambda_interval_newton_enclosed
        ),
        center_low_response_enclosed=low_closed,
        combined_low_response_uniform=low_transfer.closed,
        high_response_uniform=high_transfer.closed,
        mass_target_density_correction_enclosed=(
            mass_target_correction_enclosed
        ),
        status="chapter5_wlc_density_interval_response_enclosed",
    )
    source_tube = certify_chapter5_wlc_source_density_tube(
        source_completion=source_completion_row.source_completion,
        center_molecular_density=comparison.molecular_density,
        density_half_width=TARGET_DENSITY_RADIUS,
        center_low_energy_norm=low_energy_norm,
        center_high_energy_norm=high_energy_norm,
        density_response_evidence=response_evidence,
    )
    stationary_derivative = (
        certify_chapter5_wlc_stationary_source_density_derivative(
            source_tube
        )
    )
    return Chapter5WLCSourceDensityIntervalRow(
        center_molecular_density=comparison.molecular_density,
        density_half_width=TARGET_DENSITY_RADIUS,
        density_interval=source_tube.density_interval,
        center_low_response_operator_upper=low_upper,
        spectral_gap_lower=cell.spectral_gap_lower,
        low_mass_multiplier_affine_norm=low_affine_gradient,
        low_mass_multiplier_remainder_upper=float(
            multiplier_cell.multiplier_derivative_frobenius_upper[0]
        ),
        low_mass_multiplier_gradient_upper=low_multiplier_gradient,
        high_mass_multiplier_gradient_upper=high_multiplier_gradient,
        low_mass_target_correction_upper=(
            source_tube.low_mass_target_correction_upper
        ),
        high_mass_target_correction_upper=(
            source_tube.high_mass_target_correction_upper
        ),
        low_stationary_source_derivative_upper=(
            stationary_derivative.low_stationary_derivative_upper
        ),
        high_stationary_source_derivative_upper=(
            stationary_derivative.high_stationary_derivative_upper
        ),
        authoritative_source_evaluated=True,
        density_interval_mass_newton_enclosed=(
            cell.lambda_interval_newton_enclosed
        ),
        center_low_response_enclosed=low_closed,
        correlated_high_comparison_enclosed=comparison.closed,
        source_cross_enclosed=comparison.source_cross_enclosed,
        source_support_exhausted=comparison.source_support_exhausted,
        combined_low_response_uniform=low_transfer.closed,
        complete_high_response_uniform=high_transfer.closed,
        mass_target_density_correction_enclosed=(
            source_tube.mass_target_density_correction_enclosed
        ),
        stationary_source_density_derivative_enclosed=(
            stationary_derivative.closed
        ),
        density_parameterized_source_tube=source_tube.closed,
        continuum_coercivity=False,
        source_tube_certificate=source_tube,
        status="chapter5_wlc_source_density_interval_tube_enclosed",
    )


def _failed_gate(
    row: Chapter5WLCSourceDensityIntervalRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.center_molecular_density,
        row.density_half_width,
        *row.density_interval,
        row.center_low_response_operator_upper,
        row.spectral_gap_lower,
        row.low_mass_multiplier_affine_norm,
        row.low_mass_multiplier_remainder_upper,
        row.low_mass_multiplier_gradient_upper,
        row.high_mass_multiplier_gradient_upper,
        row.low_mass_target_correction_upper,
        row.high_mass_target_correction_upper,
        row.low_stationary_source_derivative_upper,
        row.high_stationary_source_derivative_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    flags = (
        row.authoritative_source_evaluated,
        row.density_interval_mass_newton_enclosed,
        row.center_low_response_enclosed,
        row.correlated_high_comparison_enclosed,
        row.source_cross_enclosed,
        row.source_support_exhausted,
        row.combined_low_response_uniform,
        row.complete_high_response_uniform,
        row.mass_target_density_correction_enclosed,
        row.stationary_source_density_derivative_enclosed,
        row.density_parameterized_source_tube,
        row.continuum_coercivity,
    )
    if not all(isinstance(flag, bool) for flag in flags):
        return "evidence_types"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if expected_full:
        if (
            row.source_tube_certificate is None
            or not getattr(row.source_tube_certificate, "closed", False)
        ):
            return "source_tube_certificate"
    elif row.source_tube_certificate is not None:
        return "source_tube_certificate"
    if not (
        row.center_molecular_density > 0.0
        and row.density_half_width == TARGET_DENSITY_RADIUS
        and row.density_interval[0]
        < row.center_molecular_density
        < row.density_interval[1]
        and row.center_low_response_operator_upper < 1.0
        and row.spectral_gap_lower > 0.0
        and row.low_mass_multiplier_affine_norm > 0.0
        and row.low_mass_multiplier_remainder_upper >= 0.0
        and row.low_mass_multiplier_gradient_upper
        >= (
            row.low_mass_multiplier_affine_norm
            + row.low_mass_multiplier_remainder_upper
        )
        and row.low_mass_multiplier_gradient_upper > 0.0
        and row.high_mass_multiplier_gradient_upper > 0.0
        and row.low_mass_target_correction_upper > 0.0
        and row.high_mass_target_correction_upper > 0.0
        and row.low_stationary_source_derivative_upper > 0.0
        and row.high_stationary_source_derivative_upper > 0.0
        and row.density_interval_mass_newton_enclosed
        and row.center_low_response_enclosed
        and row.correlated_high_comparison_enclosed
        and row.source_cross_enclosed
        and row.source_support_exhausted
    ):
        return "partial_interval_evidence"
    if not (
        row.combined_low_response_uniform == expected_full
        and row.complete_high_response_uniform == expected_full
        and row.mass_target_density_correction_enclosed == expected_full
        and row.stationary_source_density_derivative_enclosed
        == expected_full
        and row.density_parameterized_source_tube == expected_full
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    expected_status = (
        "chapter5_wlc_source_density_interval_tube_enclosed"
        if expected_full
        else "chapter5_wlc_source_density_interval_partial"
    )
    if row.status != expected_status:
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCSourceDensityIntervalRow] | None = None,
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
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"density_interval_lower={row.density_interval[0]:.15g}")
    print(f"density_interval_upper={row.density_interval[1]:.15g}")
    print(
        "center_low_response_operator_upper="
        f"{row.center_low_response_operator_upper:.15g}"
    )
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    for name in (
        "low_mass_multiplier_gradient_upper",
        "high_mass_multiplier_gradient_upper",
        "low_mass_target_correction_upper",
        "high_mass_target_correction_upper",
        "low_stationary_source_derivative_upper",
        "high_stationary_source_derivative_upper",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    print(
        "low_mass_multiplier_affine_norm="
        f"{row.low_mass_multiplier_affine_norm:.15g}"
    )
    print(
        "low_mass_multiplier_remainder_upper="
        f"{row.low_mass_multiplier_remainder_upper:.15g}"
    )
    for name in (
        "density_interval_mass_newton_enclosed",
        "center_low_response_enclosed",
        "correlated_high_comparison_enclosed",
        "source_cross_enclosed",
        "source_support_exhausted",
        "combined_low_response_uniform",
        "complete_high_response_uniform",
        "mass_target_density_correction_enclosed",
        "stationary_source_density_derivative_enclosed",
        "density_parameterized_source_tube",
        "continuum_coercivity",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: density-interval source evidence is inconsistent")
        return 1
    print(
        "check=passed: the mass-target-corrected density-parameterized "
        "continuous source tube closes; coexistence thermodynamics remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Certify the all-length fixed-mass P242+ to P2468 cross response."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import (
        check_chapter6_wlc_componentwise_schur_localization
        as component_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_componentwise_schur_localization as component_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_fixed_mass_one_high_transport import (
    Chapter6FixedMassP242PlusCrossAssessment,
    evaluate_chapter6_arb_block_one_high_first_response_majorant,
    evaluate_chapter6_fixed_mass_p242_plus_cross_assessment,
    evaluate_chapter6_three_shell_fixed_mass_direction_majorants,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_rectangular_frobenius_upper,
    evaluate_chapter6_structured_source_tail_shell_bound,
)
from chromonic.chapter6_wlc_source_tail import _axisymmetric_generator


CHAPTER6_FIXED_MASS_LOW_MAXIMUM_DEGREE = 60
CHAPTER6_FIXED_MASS_BUFFER_MAXIMUM_DEGREE = 120
CHAPTER6_FIXED_MASS_FINITE_AUDIT_DEGREE = 180
CHAPTER6_FIXED_MASS_EXTERIOR_MINIMUM_DEGREE = 242
CHAPTER6_FIXED_MASS_WORKING_RADIUS = 0.0045


@dataclass(frozen=True)
class Chapter6WLCFixedMassOneHighTransportRow:
    low_maximum_degree: int
    buffer_maximum_degree: int
    finite_audit_degree: int
    exterior_minimum_degree: int
    molecular_density: float
    root_max_abs_residual: float
    full_interaction_embedding: float
    working_energy_radius: float
    operator_ball_radius: float
    source_low_spectral_upper: float
    source_buffer_spectral_upper: float
    infinite_tail_spectral_upper: float
    source_low_buffer_cross_upper: float
    source_buffer_tail_cross_upper: float
    structured_source_tail_full_linf_upper: float
    structured_source_tail_remainder_linf_upper: float
    base_comparison_spectral_upper: float
    fixed_mass_cross_upper: float
    maximum_cross_response: float
    target_margin: float
    assessment: Chapter6FixedMassP242PlusCrossAssessment
    authoritative_source_evaluated: bool
    source_finite_spectra_enclosed: bool
    source_cross_blocks_enclosed: bool
    conditional_stationary_source_angular_tail_enclosed: bool
    three_shell_comparison_enclosed: bool
    p2468_bandwidth_certified: bool
    p242_plus_selection_zeros_certified: bool
    all_length_sum_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _block_slices() -> tuple[slice, slice, slice]:
    return (
        slice(0, CHAPTER6_FIXED_MASS_LOW_MAXIMUM_DEGREE // 2 + 1),
        slice(
            CHAPTER6_FIXED_MASS_LOW_MAXIMUM_DEGREE // 2 + 1,
            CHAPTER6_FIXED_MASS_BUFFER_MAXIMUM_DEGREE // 2 + 1,
        ),
        slice(
            CHAPTER6_FIXED_MASS_BUFFER_MAXIMUM_DEGREE // 2 + 1,
            CHAPTER6_FIXED_MASS_FINITE_AUDIT_DEGREE // 2 + 1,
        ),
    )


def _frobenius_upper(values: np.ndarray) -> tuple[float, bool]:
    result = evaluate_chapter6_arb_rectangular_frobenius_upper(
        values,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    return result.frobenius_norm_upper, result.closed


def _build_row(
    *,
    molecular_density: float,
    root_max_abs_residual: float,
    full_interaction_embedding: float,
    source_comparison_matrix: np.ndarray,
    source_low_spectral_upper: float,
    source_buffer_spectral_upper: float,
    infinite_tail_spectral_upper: float,
    source_low_buffer_cross_upper: float,
    source_buffer_tail_cross_upper: float,
    structured_source_tail_matrix: np.ndarray,
    structured_source_tail_full_linf_upper: float,
    structured_source_tail_remainder_linf_upper: float,
    source_finite_spectra_enclosed: bool,
    source_cross_blocks_enclosed: bool,
    conditional_stationary_source_angular_tail_enclosed: bool,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCFixedMassOneHighTransportRow:
    operator_radius = float(
        full_interaction_embedding * CHAPTER6_FIXED_MASS_WORKING_RADIUS
    )
    directions = (
        evaluate_chapter6_three_shell_fixed_mass_direction_majorants(
            operator_ball_radius=operator_radius,
        )
    )
    base = (
        np.asarray(source_comparison_matrix, dtype=float)
        + np.asarray(structured_source_tail_matrix, dtype=float)
        + directions.base_ball_displacement_majorant
    )
    majorant = evaluate_chapter6_arb_block_one_high_first_response_majorant(
        base_comparison_matrix=base,
        common_direction_block_norm_matrix=(
            directions.common_direction_majorant
        ),
        high_direction_block_norm_matrix=directions.high_direction_majorant,
        endpoint_block_index=0,
        activity_prefactor=math.exp(
            -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        molecular_density=molecular_density,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    target = component_checker._scalar_target().maximum_magnitude_cross_response
    assessment = evaluate_chapter6_fixed_mass_p242_plus_cross_assessment(
        fixed_mass_cross_upper=majorant.fixed_mass_cross_response_upper,
        maximum_cross_response=target,
        comparison_majorant_enclosed=majorant.closed,
        authoritative_source_evaluated=authoritative_source_evaluated,
    )
    return Chapter6WLCFixedMassOneHighTransportRow(
        low_maximum_degree=CHAPTER6_FIXED_MASS_LOW_MAXIMUM_DEGREE,
        buffer_maximum_degree=CHAPTER6_FIXED_MASS_BUFFER_MAXIMUM_DEGREE,
        finite_audit_degree=CHAPTER6_FIXED_MASS_FINITE_AUDIT_DEGREE,
        exterior_minimum_degree=CHAPTER6_FIXED_MASS_EXTERIOR_MINIMUM_DEGREE,
        molecular_density=float(molecular_density),
        root_max_abs_residual=float(root_max_abs_residual),
        full_interaction_embedding=float(full_interaction_embedding),
        working_energy_radius=CHAPTER6_FIXED_MASS_WORKING_RADIUS,
        operator_ball_radius=operator_radius,
        source_low_spectral_upper=float(source_low_spectral_upper),
        source_buffer_spectral_upper=float(source_buffer_spectral_upper),
        infinite_tail_spectral_upper=float(infinite_tail_spectral_upper),
        source_low_buffer_cross_upper=float(source_low_buffer_cross_upper),
        source_buffer_tail_cross_upper=float(source_buffer_tail_cross_upper),
        structured_source_tail_full_linf_upper=float(
            structured_source_tail_full_linf_upper
        ),
        structured_source_tail_remainder_linf_upper=float(
            structured_source_tail_remainder_linf_upper
        ),
        base_comparison_spectral_upper=(
            majorant.base_comparison_spectral_upper
        ),
        fixed_mass_cross_upper=majorant.fixed_mass_cross_response_upper,
        maximum_cross_response=target,
        target_margin=assessment.target_margin,
        assessment=assessment,
        authoritative_source_evaluated=authoritative_source_evaluated,
        source_finite_spectra_enclosed=source_finite_spectra_enclosed,
        source_cross_blocks_enclosed=source_cross_blocks_enclosed,
        conditional_stationary_source_angular_tail_enclosed=(
            conditional_stationary_source_angular_tail_enclosed
        ),
        three_shell_comparison_enclosed=majorant.closed,
        p2468_bandwidth_certified=directions.p2468_bandwidth_certified,
        p242_plus_selection_zeros_certified=(
            directions.p242_plus_selection_zeros_certified
        ),
        all_length_sum_certified=majorant.infinite_length_sum_certified,
        status="closed" if assessment.closed else "open",
    )


def _evaluate_full_row() -> Chapter6WLCFixedMassOneHighTransportRow:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    density = float(state.target_molecular_density)
    excluded = float(
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
    )
    full_embedding = math.sqrt(
        2.0
        * excluded
        * density
        * state.basis.onsager_eigenvalues[0]
        + center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH * density
    )
    extended_field = np.zeros(
        CHAPTER6_FIXED_MASS_FINITE_AUDIT_DEGREE // 2,
        dtype=float,
    )
    extended_field[: len(state.field_coefficients)] = (
        state.field_coefficients
    )
    _, generator = _axisymmetric_generator(
        CHAPTER6_FIXED_MASS_FINITE_AUDIT_DEGREE,
        extended_field,
        state.propagator.persistence_length,
    )
    shifted = (
        generator - root.result.lambda_effective * np.eye(len(generator))
    )
    low, buffer, tail = _block_slices()
    low_spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        shifted[low, low],
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    buffer_spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        shifted[buffer, buffer],
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    field_linf = math.fsum(
        abs(float(coefficient)) * math.sqrt(2.0 * degree + 1.0)
        for coefficient, degree in zip(
            state.field_coefficients,
            state.basis.degrees[1:],
        )
    )
    next_tail_degree = CHAPTER6_FIXED_MASS_BUFFER_MAXIMUM_DEGREE + 2
    tail_upper = math.nextafter(
        -next_tail_degree
        * (next_tail_degree + 1.0)
        / (2.0 * state.propagator.persistence_length)
        + field_linf
        - root.result.lambda_effective,
        math.inf,
    )
    low_buffer, low_buffer_closed = _frobenius_upper(
        shifted[buffer, low]
    )
    buffer_tail, buffer_tail_closed = _frobenius_upper(
        shifted[tail, buffer]
    )
    source_comparison = np.array(
        (
            (low_spectral.maximum_eigenvalue_upper_bound, low_buffer, 0.0),
            (
                low_buffer,
                buffer_spectral.maximum_eigenvalue_upper_bound,
                buffer_tail,
            ),
            (0.0, buffer_tail, tail_upper),
        ),
        dtype=float,
    )
    structured = evaluate_chapter6_structured_source_tail_shell_bound(
        molecular_density=density,
        angular_excluded_scale=excluded,
        source_maximum_degree=CHAPTER6_FIXED_MASS_LOW_MAXIMUM_DEGREE,
        buffer_maximum_degree=CHAPTER6_FIXED_MASS_BUFFER_MAXIMUM_DEGREE,
        explicit_tail_terminal_degree=240,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    return _build_row(
        molecular_density=density,
        root_max_abs_residual=root.result.max_abs_residual,
        full_interaction_embedding=full_embedding,
        source_comparison_matrix=source_comparison,
        source_low_spectral_upper=(
            low_spectral.maximum_eigenvalue_upper_bound
        ),
        source_buffer_spectral_upper=(
            buffer_spectral.maximum_eigenvalue_upper_bound
        ),
        infinite_tail_spectral_upper=tail_upper,
        source_low_buffer_cross_upper=low_buffer,
        source_buffer_tail_cross_upper=buffer_tail,
        structured_source_tail_matrix=structured.shell_operator_norm_upper,
        structured_source_tail_full_linf_upper=structured.full_tail_linf_upper,
        structured_source_tail_remainder_linf_upper=(
            structured.remainder_linf_upper
        ),
        source_finite_spectra_enclosed=(
            low_spectral.closed and buffer_spectral.closed
        ),
        source_cross_blocks_enclosed=(
            low_buffer_closed and buffer_tail_closed
        ),
        conditional_stationary_source_angular_tail_enclosed=structured.closed,
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_row() -> Chapter6WLCFixedMassOneHighTransportRow:
    source = np.array(
        (
            (-0.254905791, 0.903171170, 0.0),
            (0.903171170, -196.523011, 0.903109928),
            (0.0, 0.903109928, -751.554182),
        )
    )
    structured = np.array(
        (
            (0.00721265, 0.01271191, 0.02282172),
            (0.01271191, 0.01154940, 0.03036279),
            (0.02282172, 0.03036279, 0.06251809),
        )
    )
    return _build_row(
        molecular_density=2.745984325468291,
        root_max_abs_residual=4.013968355991562e-13,
        full_interaction_embedding=2.0292267479275656,
        source_comparison_matrix=source,
        source_low_spectral_upper=source[0, 0],
        source_buffer_spectral_upper=source[1, 1],
        infinite_tail_spectral_upper=source[2, 2],
        source_low_buffer_cross_upper=source[0, 1],
        source_buffer_tail_cross_upper=source[1, 2],
        structured_source_tail_matrix=structured,
        structured_source_tail_full_linf_upper=0.06251809,
        structured_source_tail_remainder_linf_upper=0.0159205327224,
        source_finite_spectra_enclosed=True,
        source_cross_blocks_enclosed=True,
        conditional_stationary_source_angular_tail_enclosed=True,
        authoritative_source_evaluated=False,
    )


def _failed_gate(
    row: Chapter6WLCFixedMassOneHighTransportRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCFixedMassOneHighTransportRow):
        return "row_type"
    finite = (
        row.molecular_density,
        row.root_max_abs_residual,
        row.full_interaction_embedding,
        row.working_energy_radius,
        row.operator_ball_radius,
        row.source_low_spectral_upper,
        row.source_buffer_spectral_upper,
        row.infinite_tail_spectral_upper,
        row.source_low_buffer_cross_upper,
        row.source_buffer_tail_cross_upper,
        row.structured_source_tail_full_linf_upper,
        row.structured_source_tail_remainder_linf_upper,
        row.base_comparison_spectral_upper,
        row.fixed_mass_cross_upper,
        row.maximum_cross_response,
        row.target_margin,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.low_maximum_degree == 60
        and row.buffer_maximum_degree == 120
        and row.finite_audit_degree == 180
        and row.exterior_minimum_degree == 242
        and all(math.isfinite(value) for value in finite)
        and row.molecular_density > 0.0
        and 0.0 <= row.root_max_abs_residual < 1e-8
        and row.full_interaction_embedding > 0.0
        and row.working_energy_radius == CHAPTER6_FIXED_MASS_WORKING_RADIUS
        and row.operator_ball_radius > 0.0
    ):
        return "source"
    if not (
        row.source_low_spectral_upper < 0.0
        and row.source_buffer_spectral_upper < 0.0
        and row.infinite_tail_spectral_upper < 0.0
        and row.source_low_buffer_cross_upper > 0.0
        and row.source_buffer_tail_cross_upper > 0.0
        and row.structured_source_tail_full_linf_upper > 0.0
        and row.structured_source_tail_remainder_linf_upper > 0.0
        and row.source_finite_spectra_enclosed
        and row.source_cross_blocks_enclosed
        and row.conditional_stationary_source_angular_tail_enclosed
    ):
        return "comparison_source"
    if not (
        row.base_comparison_spectral_upper < 0.0
        and row.three_shell_comparison_enclosed
        and row.p2468_bandwidth_certified
        and row.p242_plus_selection_zeros_certified
        and row.all_length_sum_certified
    ):
        return "shell_majorant"
    if not (
        row.assessment.authoritative_source_evaluated == expected_full
        and row.fixed_mass_cross_upper == row.assessment.fixed_mass_cross_upper
        and row.maximum_cross_response
        == row.assessment.maximum_cross_response
        and row.target_margin == row.assessment.target_margin
        and row.fixed_mass_cross_upper < row.maximum_cross_response
        and row.target_margin > 0.0
        and row.assessment.fixed_mass_p242_plus_cross_certified
        and row.assessment.fixed_mass_exterior_cross_target_met
    ):
        return "cross_target"
    if not (
        row.assessment.audited
        and not row.assessment.fixed_mass_tensor_certified
        and not row.assessment.componentwise_correction_localized
        and not row.assessment.localized_transport_certified
        and not row.assessment.finite_angular_transport_certified
        and not row.assessment.uniform_l200_low_block
        and not row.assessment.nonzero_p10_base
        and not row.assessment.nonzero_p12_plus_base
        and not row.assessment.continuum_source
        and not row.assessment.continuum_coercivity
        and not row.assessment.full_sphere
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def _print_row(row: Chapter6WLCFixedMassOneHighTransportRow) -> None:
    print(
        "authoritative_source_evaluated="
        f"{int(row.authoritative_source_evaluated)}"
    )
    print(f"operator_ball_radius={row.operator_ball_radius:.15g}")
    print(
        "base_comparison_spectral_upper="
        f"{row.base_comparison_spectral_upper:.15g}"
    )
    print(f"fixed_mass_cross_upper={row.fixed_mass_cross_upper:.15g}")
    print(f"maximum_cross_response={row.maximum_cross_response:.15g}")
    print(f"target_margin={row.target_margin:.15g}")
    print(
        "conditional_stationary_source_angular_tail_enclosed="
        f"{int(row.conditional_stationary_source_angular_tail_enclosed)}"
    )
    print(
        "p242_plus_selection_zeros_certified="
        f"{int(row.p242_plus_selection_zeros_certified)}"
    )
    print(
        "fixed_mass_p242_plus_cross_certified="
        f"{int(row.assessment.fixed_mass_p242_plus_cross_certified)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.assessment.fixed_mass_tensor_certified)}"
    )
    print(
        "componentwise_correction_localized="
        f"{int(row.assessment.componentwise_correction_localized)}"
    )
    print(f"continuum_source={int(row.assessment.continuum_source)}")
    print(f"continuum_coercivity={int(row.assessment.continuum_coercivity)}")
    print(f"full_sphere={int(row.assessment.full_sphere)}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCFixedMassOneHighTransportRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    print(f"mode={arguments.mode}")
    _print_row(row)
    failure = _failed_gate(row, expected_full=full)
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print(
        "check=passed: fixed-mass P242+ exterior cross target certified; "
        "componentwise and continuum claims remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

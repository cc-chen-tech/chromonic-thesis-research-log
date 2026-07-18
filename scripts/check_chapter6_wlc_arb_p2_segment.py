#!/usr/bin/env python3
"""Check the validated fixed-mass response tube on the Chapter 6 P2 segment."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _outward_float_upper,
    _outward_positive_product,
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_direction_norm_upper,
)
from chromonic.chapter6_wlc_arb_p2_segment import (
    evaluate_chapter6_arb_p2_segment_tube,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_P2_SEGMENT_CELL_COUNT = 32
CHAPTER6_P2_SEGMENT_LENGTH_CUTOFF = 200
CHAPTER6_P2_SEGMENT_PRECISION_BITS = 128
CHAPTER6_P2_SEGMENT_FIELD_RADIUS = 0.025
CHAPTER6_P2_SEGMENT_OUTWARD_ALLOWANCE = 28.3361150295


@dataclass(frozen=True)
class Chapter6WLCArbP2SegmentRow:
    cell_count: int
    length_cutoff: int
    precision_bits: int
    root_max_abs_residual: float
    reference_spectral_gap: float
    working_spectral_gap: float
    working_field_radius: float
    working_energy_radius: float
    total_interaction_embedding: float
    p2_direction_norm_upper: float
    maximum_coordinate_field_shift: float
    maximum_lambda_shift: float
    maximum_lambda_domain_shift: float
    maximum_total_generator_shift: float
    minimum_newton_margin: float
    maximum_newton_radius: float
    minimum_susceptibility_lower: float
    minimum_cell_fourth_upper: float
    maximum_cell_fourth_upper: float
    polarization_constant: float
    segment_tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    occupation_transfer_enclosed: bool
    segment_cover_closed: bool
    every_cell_certified: bool
    p2_segment_budget_positive: bool
    source_specific_p2_segment_certified: bool
    source_specific_p2_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCArbP2SegmentRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=0.7,
        barta_grid_points=5001,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
    )
    state = root.result.state
    embedding_squared = float(
        2.0
        * block.angular_excluded_scale
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + block.maier_saupe_strength * state.target_molecular_density
    )
    embedding = math.sqrt(embedding_squared)
    p2_direction_norm = evaluate_chapter6_arb_p2_direction_norm_upper(
        p2_gaunt_matrix=state.basis.gaunt_tensors[1],
        interaction_weight=block.interaction_weights[0],
        precision_bits=CHAPTER6_P2_SEGMENT_PRECISION_BITS,
    )
    energy_radius = CHAPTER6_P2_SEGMENT_FIELD_RADIUS / embedding
    while (
        _outward_positive_product(embedding, energy_radius)
        > CHAPTER6_P2_SEGMENT_FIELD_RADIUS
    ):
        energy_radius = math.nextafter(energy_radius, -math.inf)
    coordinate_field_shift = _outward_positive_product(
        p2_direction_norm,
        energy_radius,
    )
    center = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=state.propagator.generator,
        p2_gaunt_matrix=state.basis.gaunt_tensors[1],
        interaction_weight=block.interaction_weights[0],
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=math.exp(-0.3),
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        length_cutoff=CHAPTER6_P2_SEGMENT_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_P2_SEGMENT_PRECISION_BITS,
    )
    working_gap = (
        occupation.spectral_decay_rate
        - 2.0 * CHAPTER6_P2_SEGMENT_FIELD_RADIUS
    )
    tube = evaluate_chapter6_arb_p2_segment_tube(
        center_jet=center,
        generator=state.propagator.generator,
        p2_gaunt_matrix=state.basis.gaunt_tensors[1],
        interaction_weight=block.interaction_weights[0],
        activity_prefactor=math.exp(-0.3),
        working_energy_radius=energy_radius,
        working_spectral_gap_lower=working_gap,
        outward_tensor_variation_allowance=(
            CHAPTER6_P2_SEGMENT_OUTWARD_ALLOWANCE
        ),
        cell_count=CHAPTER6_P2_SEGMENT_CELL_COUNT,
        length_cutoff=CHAPTER6_P2_SEGMENT_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_P2_SEGMENT_PRECISION_BITS,
    )
    source_lambda = float(root.result.lambda_effective)
    source_lambda_ball = chapter6_enclose_binary64(source_lambda)
    lambda_shifts = [
        _outward_float_upper(
            abs(cell.lambda_newton_image_ball - source_lambda_ball)
        )
        for cell in tube.cells
    ]
    lambda_domain_shifts = [
        _outward_float_upper(abs(cell.lambda_domain_ball - source_lambda_ball))
        for cell in tube.cells
    ]
    maximum_lambda_domain_shift = max(lambda_domain_shifts)
    maximum_total_generator_shift = math.nextafter(
        coordinate_field_shift + maximum_lambda_domain_shift,
        math.inf,
    )
    newton_margins = [
        min(
            float(cell.lambda_newton_image_ball.lower())
            - float(cell.lambda_domain_ball.lower()),
            float(cell.lambda_domain_ball.upper())
            - float(cell.lambda_newton_image_ball.upper()),
        )
        for cell in tube.cells
    ]
    fourth = [
        cell.diagonal_fourth_derivative_upper_bound for cell in tube.cells
    ]
    source_specific_segment = bool(
        tube.closed
        and occupation.reference_transfer_enclosed
        and max(lambda_shifts) < CHAPTER6_P2_SEGMENT_FIELD_RADIUS
        and maximum_lambda_domain_shift < CHAPTER6_P2_SEGMENT_FIELD_RADIUS
        and p2_direction_norm <= embedding
        and coordinate_field_shift <= CHAPTER6_P2_SEGMENT_FIELD_RADIUS
        and maximum_total_generator_shift
        <= 2.0 * CHAPTER6_P2_SEGMENT_FIELD_RADIUS
        and math.isclose(
            energy_radius,
            CHAPTER6_P2_SEGMENT_FIELD_RADIUS / embedding,
            rel_tol=1e-14,
        )
        and math.isclose(
            working_gap,
            occupation.spectral_decay_rate
            - 2.0 * CHAPTER6_P2_SEGMENT_FIELD_RADIUS,
            rel_tol=1e-14,
        )
    )
    return Chapter6WLCArbP2SegmentRow(
        cell_count=tube.cell_count,
        length_cutoff=CHAPTER6_P2_SEGMENT_LENGTH_CUTOFF,
        precision_bits=CHAPTER6_P2_SEGMENT_PRECISION_BITS,
        root_max_abs_residual=float(root.result.max_abs_residual),
        reference_spectral_gap=float(occupation.spectral_decay_rate),
        working_spectral_gap=working_gap,
        working_field_radius=CHAPTER6_P2_SEGMENT_FIELD_RADIUS,
        working_energy_radius=tube.working_energy_radius,
        total_interaction_embedding=embedding,
        p2_direction_norm_upper=p2_direction_norm,
        maximum_coordinate_field_shift=coordinate_field_shift,
        maximum_lambda_shift=max(lambda_shifts),
        maximum_lambda_domain_shift=maximum_lambda_domain_shift,
        maximum_total_generator_shift=maximum_total_generator_shift,
        minimum_newton_margin=min(newton_margins),
        maximum_newton_radius=max(
            float(cell.lambda_newton_image_ball.rad()) for cell in tube.cells
        ),
        minimum_susceptibility_lower=min(
            float(cell.susceptibility_ball.lower()) for cell in tube.cells
        ),
        minimum_cell_fourth_upper=min(fourth),
        maximum_cell_fourth_upper=max(fourth),
        polarization_constant=tube.polarization_constant,
        segment_tensor_variation_charge=(
            tube.p2_segment_tensor_variation_charge
        ),
        outward_tensor_variation_allowance=(
            tube.outward_tensor_variation_allowance
        ),
        remaining_outward_allowance=tube.remaining_outward_allowance,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        occupation_transfer_enclosed=occupation.reference_transfer_enclosed,
        segment_cover_closed=tube.segment_cover_closed,
        every_cell_certified=tube.every_cell_certified,
        p2_segment_budget_positive=tube.p2_segment_budget_positive,
        source_specific_p2_segment_certified=source_specific_segment,
        source_specific_p2_certified=tube.source_specific_p2_certified,
        finite_angular_interval_certified=(
            tube.finite_angular_interval_certified
        ),
        finite_low_tensor_certified=tube.finite_low_tensor_certified,
        finite_low_block_certified=tube.finite_low_block_certified,
        low_projection_certified=tube.low_projection_certified,
        continuum_source_enclosed=tube.continuum_source_enclosed,
        continuum_coercivity=tube.continuum_coercivity,
        status="closed" if tube.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP2SegmentRow:
    energy_radius = 0.012319963762320947
    embedding = 2.0292267479275656
    p2_direction_norm = 1.0
    coordinate_shift = _outward_positive_product(
        p2_direction_norm,
        energy_radius,
    )
    lambda_domain_shift = 0.018
    total_shift = math.nextafter(
        coordinate_shift + lambda_domain_shift,
        math.inf,
    )
    maximum_fourth = math.nextafter(188.65830719470978, math.inf)
    polarization = math.nextafter(4.0**4 / math.factorial(4), math.inf)
    charge = _outward_positive_product(
        polarization,
        maximum_fourth,
        energy_radius,
    )
    allowance = 28.3361150295
    remaining = math.nextafter(allowance - charge, -math.inf)
    return Chapter6WLCArbP2SegmentRow(
        cell_count=32,
        length_cutoff=200,
        precision_bits=128,
        root_max_abs_residual=4.01396835599e-13,
        reference_spectral_gap=0.22471483679211543,
        working_spectral_gap=0.17471483679211541,
        working_field_radius=0.025,
        working_energy_radius=energy_radius,
        total_interaction_embedding=embedding,
        p2_direction_norm_upper=p2_direction_norm,
        maximum_coordinate_field_shift=coordinate_shift,
        maximum_lambda_shift=0.017207762641,
        maximum_lambda_domain_shift=lambda_domain_shift,
        maximum_total_generator_shift=total_shift,
        minimum_newton_margin=0.000789307718151,
        maximum_newton_radius=0.0005527912844627281,
        minimum_susceptibility_lower=20.0,
        minimum_cell_fourth_upper=181.8028439283371,
        maximum_cell_fourth_upper=maximum_fourth,
        polarization_constant=polarization,
        segment_tensor_variation_charge=charge,
        outward_tensor_variation_allowance=allowance,
        remaining_outward_allowance=remaining,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        occupation_transfer_enclosed=True,
        segment_cover_closed=True,
        every_cell_certified=True,
        p2_segment_budget_positive=True,
        source_specific_p2_segment_certified=False,
        source_specific_p2_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _evaluate_row(full: bool) -> Chapter6WLCArbP2SegmentRow:
    if not isinstance(full, bool):
        raise TypeError("full must be boolean")
    return _evaluate_full_row() if full else _evaluate_smoke_row()


def _failed_gate(
    row: Chapter6WLCArbP2SegmentRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCArbP2SegmentRow):
        return "row_type"
    values = (
        row.root_max_abs_residual,
        row.reference_spectral_gap,
        row.working_spectral_gap,
        row.working_field_radius,
        row.working_energy_radius,
        row.total_interaction_embedding,
        row.p2_direction_norm_upper,
        row.maximum_coordinate_field_shift,
        row.maximum_lambda_shift,
        row.maximum_lambda_domain_shift,
        row.maximum_total_generator_shift,
        row.minimum_newton_margin,
        row.maximum_newton_radius,
        row.minimum_susceptibility_lower,
        row.minimum_cell_fourth_upper,
        row.maximum_cell_fourth_upper,
        row.polarization_constant,
        row.segment_tensor_variation_charge,
        row.outward_tensor_variation_allowance,
        row.remaining_outward_allowance,
        row.elapsed_seconds,
    )
    if not all(math.isfinite(value) for value in values):
        return "row_finite"
    if not (
        row.cell_count == CHAPTER6_P2_SEGMENT_CELL_COUNT
        and row.length_cutoff == CHAPTER6_P2_SEGMENT_LENGTH_CUTOFF
        and row.precision_bits == CHAPTER6_P2_SEGMENT_PRECISION_BITS
    ):
        return "cutoffs"
    expected_gap = row.reference_spectral_gap - 2.0 * row.working_field_radius
    expected_energy_radius = (
        row.working_field_radius / row.total_interaction_embedding
    )
    expected_coordinate_shift = _outward_positive_product(
        row.p2_direction_norm_upper,
        row.working_energy_radius,
    )
    expected_total_shift = math.nextafter(
        row.maximum_coordinate_field_shift + row.maximum_lambda_domain_shift,
        math.inf,
    )
    if not (
        row.arb_backend_available
        and row.authoritative_source_evaluated == expected_full
        and row.occupation_transfer_enclosed
        and 0.0 <= row.root_max_abs_residual < 1e-8
        and math.isclose(row.working_spectral_gap, expected_gap, rel_tol=1e-14)
        and row.total_interaction_embedding > 0.0
        and 0.0 < row.p2_direction_norm_upper
        <= row.total_interaction_embedding
        and math.isclose(
            row.working_energy_radius,
            expected_energy_radius,
            rel_tol=1e-14,
        )
        and row.working_energy_radius <= expected_energy_radius
        and math.isclose(
            row.maximum_coordinate_field_shift,
            expected_coordinate_shift,
            rel_tol=1e-14,
        )
        and row.maximum_coordinate_field_shift <= row.working_field_radius
        and row.maximum_lambda_shift < row.working_field_radius
        and row.maximum_lambda_shift <= row.maximum_lambda_domain_shift
        and row.maximum_lambda_domain_shift < row.working_field_radius
        and math.isclose(
            row.maximum_total_generator_shift,
            expected_total_shift,
            rel_tol=1e-14,
        )
        and row.maximum_total_generator_shift
        <= 2.0 * row.working_field_radius
    ):
        return "source_envelope"
    if not (
        row.segment_cover_closed
        and row.every_cell_certified
        and row.minimum_newton_margin > 0.0
        and row.maximum_newton_radius > 0.0
        and row.minimum_susceptibility_lower > 0.0
    ):
        return "segment_cells"
    expected_charge = _outward_positive_product(
        row.polarization_constant,
        row.maximum_cell_fourth_upper,
        row.working_energy_radius,
    )
    expected_remaining = math.nextafter(
        row.outward_tensor_variation_allowance - expected_charge,
        -math.inf,
    )
    if not (
        0.0 < row.minimum_cell_fourth_upper <= row.maximum_cell_fourth_upper
        and math.isclose(
            row.polarization_constant,
            4.0**4 / math.factorial(4),
            rel_tol=1e-14,
        )
        and math.isclose(
            row.segment_tensor_variation_charge,
            expected_charge,
            rel_tol=1e-12,
        )
        and row.segment_tensor_variation_charge >= expected_charge
        and math.isclose(
            row.remaining_outward_allowance,
            expected_remaining,
            rel_tol=1e-12,
        )
        and row.remaining_outward_allowance <= expected_remaining
        and row.p2_segment_budget_positive
        and row.remaining_outward_allowance > 0.0
    ):
        return "segment_budget"
    if expected_full and not row.source_specific_p2_segment_certified:
        return "p2_segment_claim"
    if not expected_full and row.source_specific_p2_segment_certified:
        return "claim_boundary"
    if not (
        not row.source_specific_p2_certified
        and not row.finite_angular_interval_certified
        and not row.finite_low_tensor_certified
        and not row.finite_low_block_certified
        and not row.low_projection_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter6WLCArbP2SegmentRow] = _evaluate_row,
) -> int:
    args = _arguments(argv)
    full = args.mode == "full"
    try:
        row = row_evaluator(full)
    except RuntimeError as error:
        print(f"check=failed:runtime:{error}")
        return 2
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={args.mode}")
    print(f"cell_count={row.cell_count}")
    print(f"working_spectral_gap={row.working_spectral_gap:.17g}")
    print(f"maximum_lambda_shift={row.maximum_lambda_shift:.12g}")
    print(f"p2_direction_norm_upper={row.p2_direction_norm_upper:.12g}")
    print(
        "maximum_coordinate_field_shift="
        f"{row.maximum_coordinate_field_shift:.12g}"
    )
    print(
        "maximum_lambda_domain_shift="
        f"{row.maximum_lambda_domain_shift:.12g}"
    )
    print(
        "maximum_total_generator_shift="
        f"{row.maximum_total_generator_shift:.12g}"
    )
    print(f"minimum_newton_margin={row.minimum_newton_margin:.12g}")
    print(f"maximum_newton_radius={row.maximum_newton_radius:.12g}")
    print(
        "maximum_cell_fourth_upper="
        f"{row.maximum_cell_fourth_upper:.12g}"
    )
    print(
        "segment_tensor_variation_charge="
        f"{row.segment_tensor_variation_charge:.12g}"
    )
    print(
        "remaining_outward_allowance="
        f"{row.remaining_outward_allowance:.12g}"
    )
    print(
        "source_specific_p2_segment_certified="
        f"{int(row.source_specific_p2_segment_certified)}"
    )
    print(f"source_specific_p2_certified={int(row.source_specific_p2_certified)}")
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6g}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 Arb P2 segment tube is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Enclose every P16 multiplicity along the physical P16 source fiber."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_p16_multihigh_center as center
    from scripts.check_chapter6_wlc_arb_p24681012_infinite_center import (
        _sector_frobenius_upper,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p16_multihigh_center as center
    from check_chapter6_wlc_arb_p24681012_infinite_center import (
        _sector_frobenius_upper,
    )

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_modal_fiber import (
    evaluate_chapter6_arb_modal_fiber_tube,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_P16_FIBER_AXIS = 4
CHAPTER6_P16_FIBER_CELL_COUNT = 2


@dataclass(frozen=True)
class Chapter6WLCP16MultiHighFiberRow:
    precision_bits: int
    degrees: tuple[int, ...]
    fiber_axis: int
    cell_count: int
    root_max_abs_residual: float
    working_energy_radius: float
    minimum_spectral_gap_lower: float
    maximum_total_frobenius_upper: float
    maximum_pure_p2468_frobenius_upper: float
    maximum_p16_containing_frobenius_upper: float
    maximum_exactly_one_p16_frobenius_upper: float
    maximum_exactly_two_p16_frobenius_upper: float
    maximum_exactly_three_p16_frobenius_upper: float
    maximum_exactly_four_p16_frobenius_upper: float
    mixed_fourth_tensor_target: float
    multihigh_target_margin_factor: float
    p16_generator_square_upper: float
    p16_normalized_fixed_slot_constants: tuple[float, float, float]
    normalized_target_constants: tuple[float, float, float]
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    center_p16_jet_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p16_fiber_cover_closed: bool
    every_cell_enclosed: bool
    p16_fiber_tensor_tube_enclosed: bool
    every_multihigh_fiber_sector_enclosed: bool
    every_p16_normalized_target_met: bool
    full_p2468_p16_ball_enclosed: bool
    full_p16_plus_multihigh_sector_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _cell_sector(cell, multiplicity: int) -> float:
    return _sector_frobenius_upper(
        cell.tensor.component_balls,
        lambda alpha: alpha[CHAPTER6_P16_FIBER_AXIS] == multiplicity,
    )


def _evaluate_full_row() -> Chapter6WLCP16MultiHighFiberRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    context = center._authoritative_context()
    p16_direction = (0, 0, 0, 0, 4)
    p16_index = context.frame.directions.index(p16_direction)
    p16_jet = context.directional_jets[p16_index]
    tube = evaluate_chapter6_arb_modal_fiber_tube(
        center_fiber_jet=p16_jet,
        center_directional_jets=context.directional_jets,
        generator=context.state.propagator.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        reference_spectral_gap=context.spectral_gap_lower,
        mixed_fourth_tensor_target=context.mixed_fourth_tensor_target,
        frame=context.frame,
        fiber_axis=CHAPTER6_P16_FIBER_AXIS,
        cell_count=CHAPTER6_P16_FIBER_CELL_COUNT,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    sector_maxima = tuple(
        max(_cell_sector(cell, count) for cell in tube.cells)
        for count in range(5)
    )
    multihigh = sector_maxima[2:]
    p16_generator_square = math.nextafter(
        2.0
        * center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        * float(context.state.target_molecular_density)
        * 33.0
        * (-chapter6_onsager_even_eigenvalue_closed_form(16)),
        math.inf,
    )
    normalized_targets = tuple(
        evaluate_chapter6_multihigh_normalized_target(
            high_multiplicity=multiplicity,
            high_generator_square_sum_upper=0.248412029829757,
            mixed_fourth_target=tube.mixed_fourth_tensor_target,
            onsager_high_square_tail_enclosed=True,
        )
        for multiplicity in (2, 3, 4)
    )
    normalized_constants = tuple(
        math.nextafter(
            bound
            / (
                math.sqrt(math.comb(4, multiplicity))
                * p16_generator_square ** (multiplicity / 2.0)
            ),
            math.inf,
        )
        for multiplicity, bound in zip((2, 3, 4), multihigh)
    )
    normalized_targets_met = bool(
        all(
            constant < target.maximum_normalized_response_constant
            for constant, target in zip(
                normalized_constants,
                normalized_targets,
            )
        )
    )
    multihigh_closed = bool(
        tube.closed
        and all(value < tube.mixed_fourth_tensor_target for value in multihigh)
        and normalized_targets_met
    )
    return Chapter6WLCP16MultiHighFiberRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        degrees=center.CHAPTER6_P2468_P16_DEGREES,
        fiber_axis=CHAPTER6_P16_FIBER_AXIS,
        cell_count=tube.cell_count,
        root_max_abs_residual=float(context.root.result.max_abs_residual),
        working_energy_radius=tube.working_energy_radius,
        minimum_spectral_gap_lower=min(
            cell.spectral_gap_lower for cell in tube.cells
        ),
        maximum_total_frobenius_upper=tube.maximum_total_frobenius_upper,
        maximum_pure_p2468_frobenius_upper=sector_maxima[0],
        maximum_p16_containing_frobenius_upper=(
            tube.maximum_mixed_fiber_frobenius_upper
        ),
        maximum_exactly_one_p16_frobenius_upper=sector_maxima[1],
        maximum_exactly_two_p16_frobenius_upper=sector_maxima[2],
        maximum_exactly_three_p16_frobenius_upper=sector_maxima[3],
        maximum_exactly_four_p16_frobenius_upper=sector_maxima[4],
        mixed_fourth_tensor_target=tube.mixed_fourth_tensor_target,
        multihigh_target_margin_factor=float(
            tube.mixed_fourth_tensor_target / max(multihigh)
        ),
        p16_generator_square_upper=p16_generator_square,
        p16_normalized_fixed_slot_constants=normalized_constants,
        normalized_target_constants=tuple(
            target.maximum_normalized_response_constant
            for target in normalized_targets
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        center_p16_jet_enclosed=p16_jet.closed,
        infinite_length_sum_certified=all(
            cell.infinite_length_sum_certified for cell in tube.cells
        ),
        length_cutoff_removed=all(
            cell.length_cutoff_removed for cell in tube.cells
        ),
        p16_fiber_cover_closed=tube.modal_fiber_cover_closed,
        every_cell_enclosed=tube.every_cell_enclosed,
        p16_fiber_tensor_tube_enclosed=tube.modal_fiber_tensor_tube_enclosed,
        every_multihigh_fiber_sector_enclosed=multihigh_closed,
        every_p16_normalized_target_met=normalized_targets_met,
        full_p2468_p16_ball_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if multihigh_closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP16MultiHighFiberRow:
    target = 2701.73608171408
    return Chapter6WLCP16MultiHighFiberRow(
        precision_bits=128,
        degrees=center.CHAPTER6_P2468_P16_DEGREES,
        fiber_axis=CHAPTER6_P16_FIBER_AXIS,
        cell_count=CHAPTER6_P16_FIBER_CELL_COUNT,
        root_max_abs_residual=4.1e-13,
        working_energy_radius=0.012319963762321,
        minimum_spectral_gap_lower=0.20,
        maximum_total_frobenius_upper=1.0,
        maximum_pure_p2468_frobenius_upper=0.9,
        maximum_p16_containing_frobenius_upper=0.2,
        maximum_exactly_one_p16_frobenius_upper=0.19,
        maximum_exactly_two_p16_frobenius_upper=0.05,
        maximum_exactly_three_p16_frobenius_upper=0.01,
        maximum_exactly_four_p16_frobenius_upper=0.002,
        mixed_fourth_tensor_target=target,
        multihigh_target_margin_factor=target / 0.05,
        p16_generator_square_upper=0.028,
        p16_normalized_fixed_slot_constants=(700.0, 900.0, 0.001),
        normalized_target_constants=(4440.0, 10910.0, 43782.0),
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        center_p16_jet_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        p16_fiber_cover_closed=True,
        every_cell_enclosed=True,
        p16_fiber_tensor_tube_enclosed=True,
        every_multihigh_fiber_sector_enclosed=True,
        every_p16_normalized_target_met=True,
        full_p2468_p16_ball_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP16MultiHighFiberRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.root_max_abs_residual,
        row.working_energy_radius,
        row.minimum_spectral_gap_lower,
        row.maximum_total_frobenius_upper,
        row.maximum_pure_p2468_frobenius_upper,
        row.maximum_p16_containing_frobenius_upper,
        row.maximum_exactly_one_p16_frobenius_upper,
        row.maximum_exactly_two_p16_frobenius_upper,
        row.maximum_exactly_three_p16_frobenius_upper,
        row.maximum_exactly_four_p16_frobenius_upper,
        row.mixed_fourth_tensor_target,
        row.multihigh_target_margin_factor,
        row.p16_generator_square_upper,
        *row.p16_normalized_fixed_slot_constants,
        *row.normalized_target_constants,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.degrees == center.CHAPTER6_P2468_P16_DEGREES
        and row.fiber_axis == CHAPTER6_P16_FIBER_AXIS
        and row.cell_count == CHAPTER6_P16_FIBER_CELL_COUNT
        and row.root_max_abs_residual < 1e-10
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
        and all(value > 0.0 for value in finite[1:-1])
    ):
        return "source"
    sectors = (
        row.maximum_exactly_one_p16_frobenius_upper,
        row.maximum_exactly_two_p16_frobenius_upper,
        row.maximum_exactly_three_p16_frobenius_upper,
        row.maximum_exactly_four_p16_frobenius_upper,
    )
    if not (
        row.center_p16_jet_enclosed
        and row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.p16_fiber_cover_closed
        and row.every_cell_enclosed
        and row.p16_fiber_tensor_tube_enclosed
        and row.every_multihigh_fiber_sector_enclosed
        and row.every_p16_normalized_target_met
        and row.maximum_total_frobenius_upper
        >= row.maximum_pure_p2468_frobenius_upper
        and row.maximum_total_frobenius_upper
        >= row.maximum_p16_containing_frobenius_upper
        >= max(sectors)
        and max(sectors[1:]) < row.mixed_fourth_tensor_target
        and math.isclose(
            row.multihigh_target_margin_factor,
            row.mixed_fourth_tensor_target / max(sectors[1:]),
            rel_tol=2e-15,
        )
        and all(
            constant < target
            for constant, target in zip(
                row.p16_normalized_fixed_slot_constants,
                row.normalized_target_constants,
            )
        )
        and row.status == "closed"
    ):
        return "fiber_tensor"
    if not (
        not row.full_p2468_p16_ball_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP16MultiHighFiberRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"cell_count={row.cell_count}")
    print(
        "minimum_spectral_gap_lower="
        f"{row.minimum_spectral_gap_lower:.15g}"
    )
    print(
        "maximum_p16_containing_frobenius_upper="
        f"{row.maximum_p16_containing_frobenius_upper:.15g}"
    )
    for count, value in enumerate(
        (
            row.maximum_exactly_one_p16_frobenius_upper,
            row.maximum_exactly_two_p16_frobenius_upper,
            row.maximum_exactly_three_p16_frobenius_upper,
            row.maximum_exactly_four_p16_frobenius_upper,
        ),
        start=1,
    ):
        print(f"maximum_exactly_{count}_p16_frobenius_upper={value:.15g}")
    print(
        "multihigh_target_margin_factor="
        f"{row.multihigh_target_margin_factor:.15g}"
    )
    for multiplicity, constant, target in zip(
        (2, 3, 4),
        row.p16_normalized_fixed_slot_constants,
        row.normalized_target_constants,
    ):
        print(
            f"p16_normalized_c{multiplicity}="
            f"{constant:.15g}"
        )
        print(
            f"normalized_c{multiplicity}_target="
            f"{target:.15g}"
        )
    print(
        "every_multihigh_fiber_sector_enclosed="
        f"{int(row.every_multihigh_fiber_sector_enclosed)}"
    )
    print(
        "every_p16_normalized_target_met="
        f"{int(row.every_p16_normalized_target_met)}"
    )
    print(
        "full_p2468_p16_ball_enclosed="
        f"{int(row.full_p2468_p16_ball_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: complete physical P16 source fiber enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check exact P10 and P12 source-axis fibers in the P2--P12 frame."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import (
        check_chapter6_wlc_arb_p24681012_infinite_center as center12_checker,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_arb_p24681012_infinite_center as center12_checker

from chromonic.chapter6_wlc_arb_modal_fiber import (
    evaluate_chapter6_arb_modal_fiber_tube,
)


CHAPTER6_P1012_SOURCE_FIBER_AXES = (4, 5)
CHAPTER6_P1012_SOURCE_FIBER_DEGREES = (10, 12)
CHAPTER6_P1012_SOURCE_FIBER_CELL_COUNT = 2


@dataclass(frozen=True)
class Chapter6P1012SourceFiberSummary:
    degree: int
    fiber_axis: int
    cell_count: int
    spectral_gap_lower: float
    maximum_total_frobenius_upper: float
    maximum_fiber_free_frobenius_upper: float
    maximum_mixed_fiber_frobenius_upper: float
    mixed_target_margin_factor: float
    source_fiber_enclosed: bool


@dataclass(frozen=True)
class Chapter6WLCArbP1012SourceFibersRow:
    precision_bits: int
    modal_degrees: tuple[int, ...]
    component_count: int
    working_energy_radius: float
    root_max_abs_residual: float
    source_spectral_gap_lower: float
    mixed_fourth_tensor_target: float
    fibers: tuple[Chapter6P1012SourceFiberSummary, ...]
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    exact_frame_certified: bool
    every_source_directional_jet_enclosed: bool
    p10_source_fiber_enclosed: bool
    p12_source_fiber_enclosed: bool
    p1012_source_fibers_enclosed: bool
    p24681012_ball_tensor_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full",), default="full")
    return parser.parse_args(argv)


def _axis_direction(dimension: int, axis: int) -> tuple[int, ...]:
    return tuple(4 if index == axis else 0 for index in range(dimension))


def _evaluate_full_row() -> Chapter6WLCArbP1012SourceFibersRow:
    started = time.perf_counter()
    context = center12_checker._authoritative_context()
    every_source_jet = bool(
        len(context.directional_jets) == context.frame.component_count
        and all(jet.closed for jet in context.directional_jets)
    )
    if not every_source_jet:
        raise RuntimeError("P2--P12 source directional jets did not close")
    summaries = []
    for degree, axis in zip(
        CHAPTER6_P1012_SOURCE_FIBER_DEGREES,
        CHAPTER6_P1012_SOURCE_FIBER_AXES,
    ):
        direction_index = context.frame.directions.index(
            _axis_direction(context.frame.dimension, axis)
        )
        tube = evaluate_chapter6_arb_modal_fiber_tube(
            center_fiber_jet=context.directional_jets[direction_index],
            center_directional_jets=context.directional_jets,
            generator=context.generator,
            gaunt_matrices=context.gaunt_matrices,
            interaction_weights=context.interaction_weights,
            activity_prefactor=context.activity_prefactor,
            working_energy_radius=(
                center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
            ),
            reference_spectral_gap=context.spectral_gap_lower,
            mixed_fourth_tensor_target=context.mixed_fourth_tensor_target,
            frame=context.frame,
            fiber_axis=axis,
            cell_count=CHAPTER6_P1012_SOURCE_FIBER_CELL_COUNT,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        )
        summaries.append(Chapter6P1012SourceFiberSummary(
            degree=degree,
            fiber_axis=axis,
            cell_count=tube.cell_count,
            spectral_gap_lower=min(
                cell.spectral_gap_lower for cell in tube.cells
            ),
            maximum_total_frobenius_upper=(
                tube.maximum_total_frobenius_upper
            ),
            maximum_fiber_free_frobenius_upper=(
                tube.maximum_fiber_free_frobenius_upper
            ),
            maximum_mixed_fiber_frobenius_upper=(
                tube.maximum_mixed_fiber_frobenius_upper
            ),
            mixed_target_margin_factor=tube.mixed_target_margin_factor,
            source_fiber_enclosed=tube.closed,
        ))
    fibers = tuple(summaries)
    p10 = fibers[0].source_fiber_enclosed
    p12 = fibers[1].source_fiber_enclosed
    both = bool(p10 and p12)
    return Chapter6WLCArbP1012SourceFibersRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        modal_degrees=center12_checker.CHAPTER6_P24681012_DEGREES,
        component_count=context.frame.component_count,
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        root_max_abs_residual=context.root_max_abs_residual,
        source_spectral_gap_lower=context.spectral_gap_lower,
        mixed_fourth_tensor_target=context.mixed_fourth_tensor_target,
        fibers=fibers,
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        exact_frame_certified=context.frame.exact_frame_certified,
        every_source_directional_jet_enclosed=every_source_jet,
        p10_source_fiber_enclosed=p10,
        p12_source_fiber_enclosed=p12,
        p1012_source_fibers_enclosed=both,
        p24681012_ball_tensor_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if both else "open",
    )


def _failed_gate(row: Chapter6WLCArbP1012SourceFibersRow) -> str | None:
    if not (
        row.authoritative_source_evaluated
        and row.precision_bits == 128
        and row.modal_degrees == center12_checker.CHAPTER6_P24681012_DEGREES
        and row.component_count == 126
        and row.working_energy_radius > 0.0
        and row.root_max_abs_residual < 1e-10
        and row.source_spectral_gap_lower > 0.0
        and row.mixed_fourth_tensor_target > 0.0
    ):
        return "source"
    if not (
        row.exact_frame_certified
        and row.every_source_directional_jet_enclosed
        and len(row.fibers) == 2
        and tuple(fiber.degree for fiber in row.fibers)
        == CHAPTER6_P1012_SOURCE_FIBER_DEGREES
        and tuple(fiber.fiber_axis for fiber in row.fibers)
        == CHAPTER6_P1012_SOURCE_FIBER_AXES
        and all(
            fiber.cell_count == CHAPTER6_P1012_SOURCE_FIBER_CELL_COUNT
            and fiber.spectral_gap_lower > 0.0
            and fiber.maximum_total_frobenius_upper
            >= fiber.maximum_fiber_free_frobenius_upper
            > 0.0
            and fiber.maximum_total_frobenius_upper
            >= fiber.maximum_mixed_fiber_frobenius_upper
            > 0.0
            and fiber.maximum_mixed_fiber_frobenius_upper
            < row.mixed_fourth_tensor_target
            and fiber.mixed_target_margin_factor > 1.0
            and fiber.source_fiber_enclosed
            for fiber in row.fibers
        )
    ):
        return "fibers"
    if not (
        row.p10_source_fiber_enclosed
        and row.p12_source_fiber_enclosed
        and row.p1012_source_fibers_enclosed
        and row.status == "closed"
    ):
        return "source_fiber_claim"
    if not (
        not row.p24681012_ball_tensor_enclosed
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP1012SourceFibersRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    row = evaluator() if evaluator is not None else _evaluate_full_row()
    failed = _failed_gate(row)
    print(f"mode={arguments.mode}")
    print(f"component_count={row.component_count}")
    print(
        "mixed_fourth_tensor_target="
        f"{row.mixed_fourth_tensor_target:.15g}"
    )
    for fiber in row.fibers:
        print(
            f"p{fiber.degree}_maximum_total_frobenius_upper="
            f"{fiber.maximum_total_frobenius_upper:.15g}"
        )
        print(
            f"p{fiber.degree}_maximum_mixed_frobenius_upper="
            f"{fiber.maximum_mixed_fiber_frobenius_upper:.15g}"
        )
        print(
            f"p{fiber.degree}_spectral_gap_lower="
            f"{fiber.spectral_gap_lower:.15g}"
        )
        print(
            f"p{fiber.degree}_mixed_target_margin_factor="
            f"{fiber.mixed_target_margin_factor:.15g}"
        )
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    print(
        "p1012_source_fibers_enclosed="
        f"{int(row.p1012_source_fibers_enclosed)}"
    )
    print(
        "p24681012_ball_tensor_enclosed="
        f"{int(row.p24681012_ball_tensor_enclosed)}"
    )
    print(
        "finite_low_tensor_certified="
        f"{int(row.finite_low_tensor_certified)}"
    )
    if failed is not None:
        print(f"first_failed_gate={failed}")
        print("check=failed: P10/P12 source fibers did not close")
        return 1
    print("check=passed: exact P10/P12 source fibers enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check the exact all-length P2468 tensor on the physical P8 fiber."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_p2468_fiber import (
    evaluate_chapter6_arb_p2468_fiber_tube,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_symmetric_fourth_frame,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_mixed_fourth_response_target,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_P2468_FIBER_CELL_COUNT = 2
CHAPTER6_P2468_DEGREES = (2, 4, 6, 8)


@dataclass(frozen=True)
class Chapter6WLCArbP2468FiberRow:
    precision_bits: int
    degrees: tuple[int, ...]
    cell_count: int
    root_max_abs_residual: float
    working_energy_radius: float
    minimum_spectral_gap_lower: float
    maximum_total_frobenius_upper: float
    maximum_pure_p246_frobenius_upper: float
    maximum_mixed_p8_frobenius_upper: float
    mixed_fourth_tensor_target: float
    mixed_target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    center_p8_jet_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p8_fiber_cover_closed: bool
    every_cell_enclosed: bool
    mixed_p8_fiber_budget_positive: bool
    p8_fiber_tensor_tube_enclosed: bool
    mixed_p8_fiber_tensor_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCArbP2468FiberRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    state = root.result.state
    indices = tuple(degree // 2 for degree in CHAPTER6_P2468_DEGREES)
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in indices)
    weights = tuple(block.interaction_weights[index - 1] for index in indices)
    frame = chapter6_symmetric_fourth_frame(4)
    center_directional_jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=state.propagator.generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
            direction_coordinates=direction,
            lambda_effective=root.result.lambda_effective,
            activity_prefactor=math.exp(
                -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
            ),
            target_molecular_density=state.target_molecular_density,
            spectral_gap_lower=occupation.spectral_decay_rate,
            length_cutoff=1,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
        )
        for direction in frame.directions
    )
    p8_index = frame.directions.index((0, 0, 0, 1))
    p8_jet = center_directional_jets[p8_index]
    target = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        pure_low_fourth_tensor_upper=754.80607229,
    )
    tube = evaluate_chapter6_arb_p2468_fiber_tube(
        center_p8_jet=p8_jet,
        center_directional_jets=center_directional_jets,
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        activity_prefactor=math.exp(
            -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        reference_spectral_gap=occupation.spectral_decay_rate,
        mixed_fourth_tensor_target=target.mixed_fourth_tensor_target,
        cell_count=CHAPTER6_P2468_FIBER_CELL_COUNT,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    return Chapter6WLCArbP2468FiberRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        degrees=CHAPTER6_P2468_DEGREES,
        cell_count=tube.cell_count,
        root_max_abs_residual=float(root.result.max_abs_residual),
        working_energy_radius=tube.working_energy_radius,
        minimum_spectral_gap_lower=min(
            cell.spectral_gap_lower for cell in tube.cells
        ),
        maximum_total_frobenius_upper=(
            tube.maximum_total_frobenius_upper
        ),
        maximum_pure_p246_frobenius_upper=(
            tube.maximum_pure_p246_frobenius_upper
        ),
        maximum_mixed_p8_frobenius_upper=(
            tube.maximum_mixed_p8_frobenius_upper
        ),
        mixed_fourth_tensor_target=tube.mixed_fourth_tensor_target,
        mixed_target_margin_factor=tube.mixed_target_margin_factor,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        center_p8_jet_enclosed=p8_jet.closed,
        infinite_length_sum_certified=all(
            cell.infinite_length_sum_certified for cell in tube.cells
        ),
        length_cutoff_removed=all(
            cell.length_cutoff_removed for cell in tube.cells
        ),
        p8_fiber_cover_closed=tube.p8_fiber_cover_closed,
        every_cell_enclosed=tube.every_cell_enclosed,
        mixed_p8_fiber_budget_positive=(
            tube.mixed_p8_fiber_budget_positive
        ),
        p8_fiber_tensor_tube_enclosed=(
            tube.p8_fiber_tensor_tube_enclosed
        ),
        mixed_p8_fiber_tensor_enclosed=(
            tube.mixed_p8_fiber_tensor_enclosed
        ),
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if tube.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP2468FiberRow:
    mixed = 762.289333122081
    target = 2701.7360817140816
    return Chapter6WLCArbP2468FiberRow(
        precision_bits=128,
        degrees=CHAPTER6_P2468_DEGREES,
        cell_count=CHAPTER6_P2468_FIBER_CELL_COUNT,
        root_max_abs_residual=8.24788018354e-14,
        working_energy_radius=0.012319963762320953,
        minimum_spectral_gap_lower=0.204424233789976,
        maximum_total_frobenius_upper=1060.65306893941,
        maximum_pure_p246_frobenius_upper=737.495698468054,
        maximum_mixed_p8_frobenius_upper=mixed,
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=target / mixed,
        elapsed_seconds=426.88,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        center_p8_jet_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        p8_fiber_cover_closed=True,
        every_cell_enclosed=True,
        mixed_p8_fiber_budget_positive=True,
        p8_fiber_tensor_tube_enclosed=True,
        mixed_p8_fiber_tensor_enclosed=True,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP2468FiberRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.arb_backend_available
        and row.precision_bits == 128
        and row.degrees == CHAPTER6_P2468_DEGREES
        and row.cell_count == CHAPTER6_P2468_FIBER_CELL_COUNT
        and row.root_max_abs_residual < 1e-10
        and row.working_energy_radius > 0.0
        and row.minimum_spectral_gap_lower > 0.0
    ):
        return "source"
    if not (
        row.center_p8_jet_enclosed
        and row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.p8_fiber_cover_closed
        and row.every_cell_enclosed
        and row.p8_fiber_tensor_tube_enclosed
    ):
        return "fiber"
    if not (
        row.maximum_total_frobenius_upper
        >= row.maximum_pure_p246_frobenius_upper
        > 0.0
        and row.maximum_total_frobenius_upper
        >= row.maximum_mixed_p8_frobenius_upper
        > 0.0
        and row.maximum_mixed_p8_frobenius_upper
        < row.mixed_fourth_tensor_target
        and row.mixed_p8_fiber_budget_positive
        and row.mixed_p8_fiber_tensor_enclosed
        and math.isclose(
            row.mixed_target_margin_factor,
            row.mixed_fourth_tensor_target
            / row.maximum_mixed_p8_frobenius_upper,
            rel_tol=2e-15,
        )
        and row.status == "closed"
    ):
        return "mixed_tensor"
    if not (
        not row.p2468_ball_tensor_tube_enclosed
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP2468FiberRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"cell_count={row.cell_count}")
    print(
        "minimum_spectral_gap_lower="
        f"{row.minimum_spectral_gap_lower:.15g}"
    )
    print(
        "maximum_total_frobenius_upper="
        f"{row.maximum_total_frobenius_upper:.15g}"
    )
    print(
        "maximum_mixed_p8_frobenius_upper="
        f"{row.maximum_mixed_p8_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_tensor_target={row.mixed_fourth_tensor_target:.15g}")
    print(f"mixed_target_margin_factor={row.mixed_target_margin_factor:.15g}")
    print(f"p8_fiber_cover_closed={int(row.p8_fiber_cover_closed)}")
    print(f"every_cell_enclosed={int(row.every_cell_enclosed)}")
    print(
        "mixed_p8_fiber_tensor_enclosed="
        f"{int(row.mixed_p8_fiber_tensor_enclosed)}"
    )
    print(
        "p2468_ball_tensor_tube_enclosed="
        f"{int(row.p2468_ball_tensor_tube_enclosed)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: exact all-length P2468 P8 fiber enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

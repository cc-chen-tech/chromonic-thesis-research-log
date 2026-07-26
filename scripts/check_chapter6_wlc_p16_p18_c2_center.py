#!/usr/bin/env python3
"""Enclose the source-center fixed-slot C2 block for P16 and P18."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_symmetric_cubic_frame,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_center_tensor,
)
from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_mixed_fourth_response_target,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
    evaluate_chapter6_two_high_fixed_slot_block,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_C2_LOW_DEGREES = (2, 4, 6, 8)
CHAPTER6_C2_HIGH_DEGREES = (16, 18)
CHAPTER6_C2_COMMON_DEGREES = (*CHAPTER6_C2_LOW_DEGREES, 18)
CHAPTER6_C2_COMMON_HIGH_AXIS = 4
CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER = 0.248412029829757


@dataclass(frozen=True)
class Chapter6WLCP16P18C2CenterRow:
    precision_bits: int
    low_degrees: tuple[int, ...]
    high_degrees: tuple[int, int]
    common_frame_dimension: int
    direction_count: int
    selected_low_pair_component_count: int
    root_max_abs_residual: float
    spectral_gap_lower: float
    p16_generator_square_upper: float
    p18_generator_square_upper: float
    fixed_slot_low_pair_frobenius_upper: float
    normalized_c2_upper: float
    normalized_c2_target: float
    normalized_target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    exact_cubic_frame_certified: bool
    every_common_multiplier_jet_enclosed: bool
    correlated_one_high_tensor_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    cross_degree_c2_center_enclosed: bool
    physical_p2468_base_ball_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    full_p16_plus_multihigh_sector_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _generator_square_upper(degree: int, molecular_density: float) -> float:
    value = (
        2.0
        * center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        * molecular_density
        * (2 * degree + 1)
        * (-chapter6_onsager_even_eigenvalue_closed_form(degree))
    )
    return math.nextafter(value, math.inf)


def _evaluate_full_row() -> Chapter6WLCP16P18C2CenterRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    susceptibility = evaluate_chapter6_fixed_density_susceptibility_block(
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
    common_indices = tuple(
        degree // 2 for degree in CHAPTER6_C2_COMMON_DEGREES
    )
    common_gaunts = tuple(
        state.basis.gaunt_tensors[index] for index in common_indices
    )
    common_weights = tuple(
        susceptibility.interaction_weights[index - 1]
        for index in common_indices
    )
    frame = chapter6_symmetric_cubic_frame(
        len(CHAPTER6_C2_COMMON_DEGREES)
    )
    activity = math.exp(
        -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
    )
    common_jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=state.propagator.generator,
            gaunt_matrices=common_gaunts,
            interaction_weights=common_weights,
            direction_coordinates=direction,
            lambda_effective=root.result.lambda_effective,
            activity_prefactor=activity,
            target_molecular_density=state.target_molecular_density,
            spectral_gap_lower=occupation.spectral_decay_rate,
            length_cutoff=1,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
        )
        for direction in frame.directions
    )
    if not all(jet.closed for jet in common_jets):
        raise RuntimeError("at least one P2468+P18 common jet did not close")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        generator_ball = _arb_matrix_from_binary64(
            np.asarray(state.propagator.generator, dtype=float),
            arb_mat,
        )
        common_gaunt_balls = tuple(
            _arb_matrix_from_binary64(np.asarray(matrix, dtype=float), arb_mat)
            for matrix in common_gaunts
        )
        common_weight_roots = tuple(
            chapter6_enclose_binary64(weight).sqrt()
            for weight in common_weights
        )
        common_direction_balls = []
        multiplier_families = []
        for direction, jet in zip(frame.directions, common_jets):
            norm = arb(sum(entry * entry for entry in direction)).sqrt()
            direction_ball = arb_mat(
                generator_ball.nrows(),
                generator_ball.ncols(),
            )
            for coordinate, gaunt_ball, weight_root in zip(
                direction,
                common_gaunt_balls,
                common_weight_roots,
            ):
                direction_ball += (
                    gaunt_ball
                    * (-arb(coordinate) * weight_root / norm)
                )
            common_direction_balls.append(direction_ball)
            multiplier_families.append(
                tuple(jet.multiplier_coefficient_balls[:4])
            )

        p16_index = CHAPTER6_C2_HIGH_DEGREES[0] // 2
        p16_gaunt = _arb_matrix_from_binary64(
            np.asarray(state.basis.gaunt_tensors[p16_index], dtype=float),
            arb_mat,
        )
        p16_weight = chapter6_enclose_binary64(
            susceptibility.interaction_weights[p16_index - 1]
        )
        p16_direction = p16_gaunt * (-p16_weight.sqrt())
        correlated = evaluate_chapter6_arb_correlated_one_high_center_tensor(
            generator_ball=generator_ball,
            common_direction_balls=tuple(common_direction_balls),
            multiplier_coefficient_families=tuple(multiplier_families),
            high_direction_ball=p16_direction,
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(
                state.target_molecular_density
            ),
            spectral_gap_lower=occupation.spectral_decay_rate,
            frame=frame,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        )
    finally:
        ctx.prec = previous

    component_uppers = {
        alpha: math.nextafter(float(abs(value).upper()), math.inf)
        for alpha, value in correlated.tensor.component_balls.items()
    }
    fixed_slot = evaluate_chapter6_two_high_fixed_slot_block(
        component_absolute_uppers=component_uppers,
        common_high_axis=CHAPTER6_C2_COMMON_HIGH_AXIS,
    )
    density = float(state.target_molecular_density)
    p16_square = _generator_square_upper(16, density)
    p18_square = _generator_square_upper(18, density)
    normalized_c2 = math.nextafter(
        fixed_slot.fixed_slot_frobenius_upper
        / math.sqrt(p16_square * p18_square),
        math.inf,
    )
    mixed_target = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        pure_low_fourth_tensor_upper=754.80607229,
    ).mixed_fourth_tensor_target
    normalized_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=(
            CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=mixed_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    enclosed = bool(
        frame.exact_frame_certified
        and all(jet.closed for jet in common_jets)
        and correlated.closed
        and fixed_slot.closed
        and fixed_slot.selected_component_count == 10
        and normalized_c2 < normalized_target
    )
    return Chapter6WLCP16P18C2CenterRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        low_degrees=CHAPTER6_C2_LOW_DEGREES,
        high_degrees=CHAPTER6_C2_HIGH_DEGREES,
        common_frame_dimension=frame.dimension,
        direction_count=frame.component_count,
        selected_low_pair_component_count=(
            fixed_slot.selected_component_count
        ),
        root_max_abs_residual=float(root.result.max_abs_residual),
        spectral_gap_lower=occupation.spectral_decay_rate,
        p16_generator_square_upper=p16_square,
        p18_generator_square_upper=p18_square,
        fixed_slot_low_pair_frobenius_upper=(
            fixed_slot.fixed_slot_frobenius_upper
        ),
        normalized_c2_upper=normalized_c2,
        normalized_c2_target=normalized_target,
        normalized_target_margin_factor=normalized_target / normalized_c2,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        exact_cubic_frame_certified=frame.exact_frame_certified,
        every_common_multiplier_jet_enclosed=all(
            jet.closed for jet in common_jets
        ),
        correlated_one_high_tensor_enclosed=correlated.closed,
        infinite_length_sum_certified=all(
            jet.infinite_length_sum_certified for jet in common_jets
        ),
        length_cutoff_removed=all(
            jet.length_cutoff_removed for jet in common_jets
        ),
        cross_degree_c2_center_enclosed=enclosed,
        physical_p2468_base_ball_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP16P18C2CenterRow:
    return Chapter6WLCP16P18C2CenterRow(
        precision_bits=128,
        low_degrees=CHAPTER6_C2_LOW_DEGREES,
        high_degrees=CHAPTER6_C2_HIGH_DEGREES,
        common_frame_dimension=5,
        direction_count=35,
        selected_low_pair_component_count=10,
        root_max_abs_residual=4.1e-13,
        spectral_gap_lower=0.22,
        p16_generator_square_upper=0.0285,
        p18_generator_square_upper=0.0200,
        fixed_slot_low_pair_frobenius_upper=0.1,
        normalized_c2_upper=4.2,
        normalized_c2_target=4440.1,
        normalized_target_margin_factor=1057.1,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_cubic_frame_certified=True,
        every_common_multiplier_jet_enclosed=True,
        correlated_one_high_tensor_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        cross_degree_c2_center_enclosed=True,
        physical_p2468_base_ball_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP16P18C2CenterRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.root_max_abs_residual,
        row.spectral_gap_lower,
        row.p16_generator_square_upper,
        row.p18_generator_square_upper,
        row.fixed_slot_low_pair_frobenius_upper,
        row.normalized_c2_upper,
        row.normalized_c2_target,
        row.normalized_target_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.low_degrees == CHAPTER6_C2_LOW_DEGREES
        and row.high_degrees == CHAPTER6_C2_HIGH_DEGREES
        and row.common_frame_dimension == 5
        and row.direction_count == 35
        and row.selected_low_pair_component_count == 10
        and row.root_max_abs_residual < 1e-10
        and row.spectral_gap_lower > 0.0
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.exact_cubic_frame_certified
        and row.every_common_multiplier_jet_enclosed
        and row.correlated_one_high_tensor_enclosed
        and row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.cross_degree_c2_center_enclosed
        and row.normalized_c2_upper < row.normalized_c2_target
        and row.normalized_target_margin_factor > 1.0
        and row.status == "closed"
    ):
        return "cross_degree_c2"
    if not (
        not row.physical_p2468_base_ball_enclosed
        and not row.uniform_all_degree_c2_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP16P18C2CenterRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(f"direction_count={row.direction_count}")
    print(
        "selected_low_pair_component_count="
        f"{row.selected_low_pair_component_count}"
    )
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    print(
        "fixed_slot_low_pair_frobenius_upper="
        f"{row.fixed_slot_low_pair_frobenius_upper:.15g}"
    )
    print(f"normalized_c2_upper={row.normalized_c2_upper:.15g}")
    print(f"normalized_c2_target={row.normalized_c2_target:.15g}")
    print(
        "normalized_target_margin_factor="
        f"{row.normalized_target_margin_factor:.15g}"
    )
    print(
        "cross_degree_c2_center_enclosed="
        f"{int(row.cross_degree_c2_center_enclosed)}"
    )
    print(
        "physical_p2468_base_ball_enclosed="
        f"{int(row.physical_p2468_base_ball_enclosed)}"
    )
    print(
        "uniform_all_degree_c2_enclosed="
        f"{int(row.uniform_all_degree_c2_enclosed)}"
    )
    print(
        "full_p16_plus_multihigh_sector_enclosed="
        f"{int(row.full_p16_plus_multihigh_sector_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: source-center P16/P18 fixed-slot C2 enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

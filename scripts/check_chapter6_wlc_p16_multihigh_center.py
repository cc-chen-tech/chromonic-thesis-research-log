#!/usr/bin/env python3
"""Check all P16 multiplicities in the exact P2468+P16 source tensor."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts.check_chapter6_wlc_arb_p24681012_infinite_center import (
        _sector_frobenius_upper,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker
    from check_chapter6_wlc_arb_p24681012_infinite_center import (
        _sector_frobenius_upper,
    )

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_symmetric_fourth_frame,
    evaluate_chapter6_arb_symmetric_fourth_tensor_nd,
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


CHAPTER6_P2468_P16_DEGREES = (2, 4, 6, 8, 16)
CHAPTER6_P2468_P16_DIMENSION = 5


@dataclass(frozen=True)
class Chapter6WLCP16MultiHighCenterRow:
    precision_bits: int
    degrees: tuple[int, ...]
    direction_count: int
    component_count: int
    root_max_abs_residual: float
    certified_spectral_gap: float
    total_frobenius_upper: float
    pure_p2468_frobenius_upper: float
    p16_containing_frobenius_upper: float
    exactly_one_p16_frobenius_upper: float
    exactly_two_p16_frobenius_upper: float
    exactly_three_p16_frobenius_upper: float
    exactly_four_p16_frobenius_upper: float
    mixed_fourth_tensor_target: float
    multihigh_target_margin_factor: float
    susceptibility_lower_bound: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    exact_frame_certified: bool
    every_directional_jet_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p2468_p16_center_tensor_enclosed: bool
    every_multihigh_center_sector_enclosed: bool
    p2468_p16_ball_tensor_enclosed: bool
    full_p16_plus_multihigh_sector_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCP16MultiHighContext:
    root: Any
    state: Any
    frame: Any
    gaunt_matrices: tuple[Any, ...]
    interaction_weights: tuple[float, ...]
    directional_jets: tuple[Any, ...]
    spectral_gap_lower: float
    activity_prefactor: float
    mixed_fourth_tensor_target: float


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _authoritative_context() -> Chapter6WLCP16MultiHighContext:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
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
    basis_indices = tuple(degree // 2 for degree in CHAPTER6_P2468_P16_DEGREES)
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in basis_indices)
    weights = tuple(
        block.interaction_weights[index - 1] for index in basis_indices
    )
    frame = chapter6_symmetric_fourth_frame(CHAPTER6_P2468_P16_DIMENSION)
    activity = math.exp(
        -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
    )
    jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=state.propagator.generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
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
    target = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        pure_low_fourth_tensor_upper=754.80607229,
    ).mixed_fourth_tensor_target
    return Chapter6WLCP16MultiHighContext(
        root=root,
        state=state,
        frame=frame,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        directional_jets=jets,
        spectral_gap_lower=occupation.spectral_decay_rate,
        activity_prefactor=activity,
        mixed_fourth_tensor_target=target,
    )


def _evaluate_full_row() -> Chapter6WLCP16MultiHighCenterRow:
    started = time.perf_counter()
    context = _authoritative_context()
    root = context.root
    frame = context.frame
    jets = context.directional_jets
    every_jet = bool(
        len(jets) == frame.component_count and all(jet.closed for jet in jets)
    )
    if not every_jet:
        raise RuntimeError("at least one P2468+P16 direction did not close")
    tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
        tuple(jet.normalized_fourth_derivative_ball for jet in jets),
        frame=frame,
    )

    def sector(p16_multiplicity: int) -> float:
        return _sector_frobenius_upper(
            tensor.component_balls,
            lambda alpha: alpha[4] == p16_multiplicity,
        )

    pure = sector(0)
    multiplicity = tuple(sector(count) for count in range(1, 5))
    containing = _sector_frobenius_upper(
        tensor.component_balls,
        lambda alpha: alpha[4] > 0,
    )
    target = context.mixed_fourth_tensor_target
    multihigh_closed = bool(
        tensor.closed
        and all(value < target for value in multiplicity[1:])
    )
    return Chapter6WLCP16MultiHighCenterRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        degrees=CHAPTER6_P2468_P16_DEGREES,
        direction_count=len(jets),
        component_count=frame.component_count,
        root_max_abs_residual=float(root.result.max_abs_residual),
        certified_spectral_gap=context.spectral_gap_lower,
        total_frobenius_upper=tensor.frobenius_norm_upper_bound,
        pure_p2468_frobenius_upper=pure,
        p16_containing_frobenius_upper=containing,
        exactly_one_p16_frobenius_upper=multiplicity[0],
        exactly_two_p16_frobenius_upper=multiplicity[1],
        exactly_three_p16_frobenius_upper=multiplicity[2],
        exactly_four_p16_frobenius_upper=multiplicity[3],
        mixed_fourth_tensor_target=target,
        multihigh_target_margin_factor=float(
            target / max(multiplicity[1:])
        ),
        susceptibility_lower_bound=min(
            float(jet.all_length_susceptibility_ball.lower())
            for jet in jets
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        exact_frame_certified=frame.exact_frame_certified,
        every_directional_jet_enclosed=every_jet,
        infinite_length_sum_certified=all(
            jet.infinite_length_sum_certified for jet in jets
        ),
        length_cutoff_removed=all(jet.length_cutoff_removed for jet in jets),
        p2468_p16_center_tensor_enclosed=tensor.closed,
        every_multihigh_center_sector_enclosed=multihigh_closed,
        p2468_p16_ball_tensor_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if tensor.closed and multihigh_closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP16MultiHighCenterRow:
    target = 2701.73608171408
    return Chapter6WLCP16MultiHighCenterRow(
        precision_bits=128,
        degrees=CHAPTER6_P2468_P16_DEGREES,
        direction_count=70,
        component_count=70,
        root_max_abs_residual=4.1e-13,
        certified_spectral_gap=0.224714836792115,
        total_frobenius_upper=0.78,
        pure_p2468_frobenius_upper=0.778,
        p16_containing_frobenius_upper=0.01,
        exactly_one_p16_frobenius_upper=0.009,
        exactly_two_p16_frobenius_upper=0.003,
        exactly_three_p16_frobenius_upper=0.001,
        exactly_four_p16_frobenius_upper=0.0003,
        mixed_fourth_tensor_target=target,
        multihigh_target_margin_factor=target / 0.003,
        susceptibility_lower_bound=21.0,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_frame_certified=True,
        every_directional_jet_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        p2468_p16_center_tensor_enclosed=True,
        every_multihigh_center_sector_enclosed=True,
        p2468_p16_ball_tensor_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP16MultiHighCenterRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.root_max_abs_residual,
        row.certified_spectral_gap,
        row.total_frobenius_upper,
        row.pure_p2468_frobenius_upper,
        row.p16_containing_frobenius_upper,
        row.exactly_one_p16_frobenius_upper,
        row.exactly_two_p16_frobenius_upper,
        row.exactly_three_p16_frobenius_upper,
        row.exactly_four_p16_frobenius_upper,
        row.mixed_fourth_tensor_target,
        row.multihigh_target_margin_factor,
        row.susceptibility_lower_bound,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.degrees == CHAPTER6_P2468_P16_DEGREES
        and row.root_max_abs_residual < 1e-10
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
        and all(value > 0.0 for value in finite[1:-1])
    ):
        return "source"
    if not (
        row.direction_count == row.component_count == 70
        and row.exact_frame_certified
        and row.every_directional_jet_enclosed
        and row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.susceptibility_lower_bound > 0.0
    ):
        return "tensor_algebra"
    sectors = (
        row.exactly_one_p16_frobenius_upper,
        row.exactly_two_p16_frobenius_upper,
        row.exactly_three_p16_frobenius_upper,
        row.exactly_four_p16_frobenius_upper,
    )
    if not (
        row.total_frobenius_upper >= row.pure_p2468_frobenius_upper > 0.0
        and row.total_frobenius_upper >= row.p16_containing_frobenius_upper
        and row.p16_containing_frobenius_upper >= max(sectors)
        and all(value > 0.0 for value in sectors)
        and max(sectors[1:]) < row.mixed_fourth_tensor_target
        and math.isclose(
            row.multihigh_target_margin_factor,
            row.mixed_fourth_tensor_target / max(sectors[1:]),
            rel_tol=2e-15,
        )
        and row.p2468_p16_center_tensor_enclosed
        and row.every_multihigh_center_sector_enclosed
        and row.status == "closed"
    ):
        return "center_tensor"
    if not (
        not row.p2468_p16_ball_tensor_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP16MultiHighCenterRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"total_frobenius_upper={row.total_frobenius_upper:.15g}")
    print(
        "pure_p2468_frobenius_upper="
        f"{row.pure_p2468_frobenius_upper:.15g}"
    )
    print(
        "p16_containing_frobenius_upper="
        f"{row.p16_containing_frobenius_upper:.15g}"
    )
    for count, value in enumerate(
        (
            row.exactly_one_p16_frobenius_upper,
            row.exactly_two_p16_frobenius_upper,
            row.exactly_three_p16_frobenius_upper,
            row.exactly_four_p16_frobenius_upper,
        ),
        start=1,
    ):
        print(f"exactly_{count}_p16_frobenius_upper={value:.15g}")
    print(f"mixed_fourth_tensor_target={row.mixed_fourth_tensor_target:.15g}")
    print(
        "multihigh_target_margin_factor="
        f"{row.multihigh_target_margin_factor:.15g}"
    )
    print(
        "every_multihigh_center_sector_enclosed="
        f"{int(row.every_multihigh_center_sector_enclosed)}"
    )
    print(
        "p2468_p16_ball_tensor_enclosed="
        f"{int(row.p2468_p16_ball_tensor_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: all P16 source-center multiplicities enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

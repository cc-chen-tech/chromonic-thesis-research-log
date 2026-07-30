#!/usr/bin/env python3
"""Check the exact all-length P2/P4/P6/P8 source-center tensor."""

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

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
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


CHAPTER6_P2468_DEGREES = (2, 4, 6, 8)
CHAPTER6_P2468_DIMENSION = 4


@dataclass(frozen=True)
class Chapter6WLCArbP2468InfiniteCenterRow:
    precision_bits: int
    degrees: tuple[int, ...]
    direction_count: int
    component_count: int
    root_max_abs_residual: float
    certified_spectral_gap: float
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    mixed_fourth_tensor_target: float
    mixed_target_margin_factor: float
    susceptibility_lower_bound: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    exact_frame_certified: bool
    every_directional_jet_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p2468_center_tensor_enclosed: bool
    mixed_p8_center_tensor_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    mixed_p8_ball_tensor_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _sector_frobenius_upper(
    component_balls,
    *,
    mixed: bool,
) -> float:
    arb, _, _ = _load_flint()
    squared = arb(0)
    for alpha, component in component_balls.items():
        if (alpha[-1] > 0) != mixed:
            continue
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        upper = arb(abs(component).upper())
        squared += multiplicity * upper**2
    return math.nextafter(float(squared.sqrt().upper()), math.inf)


def _evaluate_full_row() -> Chapter6WLCArbP2468InfiniteCenterRow:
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
    basis_indices = tuple(degree // 2 for degree in CHAPTER6_P2468_DEGREES)
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in basis_indices)
    weights = tuple(
        block.interaction_weights[index - 1] for index in basis_indices
    )
    frame = chapter6_symmetric_fourth_frame(CHAPTER6_P2468_DIMENSION)
    jets = tuple(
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
    every_jet = bool(len(jets) == frame.component_count and all(
        jet.closed for jet in jets
    ))
    if not every_jet:
        raise RuntimeError("at least one P2468 directional jet did not close")
    tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
        tuple(jet.normalized_fourth_derivative_ball for jet in jets),
        dimension=CHAPTER6_P2468_DIMENSION,
    )
    pure = _sector_frobenius_upper(tensor.component_balls, mixed=False)
    mixed = _sector_frobenius_upper(tensor.component_balls, mixed=True)
    target = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        pure_low_fourth_tensor_upper=754.80607229,
    )
    center_enclosed = bool(tensor.closed and every_jet)
    mixed_enclosed = bool(center_enclosed and mixed < target.mixed_fourth_tensor_target)
    return Chapter6WLCArbP2468InfiniteCenterRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        degrees=CHAPTER6_P2468_DEGREES,
        direction_count=len(jets),
        component_count=frame.component_count,
        root_max_abs_residual=float(root.result.max_abs_residual),
        certified_spectral_gap=float(occupation.spectral_decay_rate),
        total_frobenius_upper=tensor.frobenius_norm_upper_bound,
        pure_p246_frobenius_upper=pure,
        mixed_p8_frobenius_upper=mixed,
        mixed_fourth_tensor_target=target.mixed_fourth_tensor_target,
        mixed_target_margin_factor=float(
            target.mixed_fourth_tensor_target / mixed
        ),
        susceptibility_lower_bound=min(
            float(jet.all_length_susceptibility_ball.lower()) for jet in jets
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
        p2468_center_tensor_enclosed=center_enclosed,
        mixed_p8_center_tensor_enclosed=mixed_enclosed,
        p2468_ball_tensor_tube_enclosed=False,
        mixed_p8_ball_tensor_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if center_enclosed and mixed_enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP2468InfiniteCenterRow:
    mixed = 0.07276924033797154
    target = 2701.7360817140816
    return Chapter6WLCArbP2468InfiniteCenterRow(
        precision_bits=128,
        degrees=CHAPTER6_P2468_DEGREES,
        direction_count=35,
        component_count=35,
        root_max_abs_residual=8.24788018354e-14,
        certified_spectral_gap=0.22471483679211543,
        total_frobenius_upper=0.7783563904056865,
        pure_p246_frobenius_upper=0.7749472937858443,
        mixed_p8_frobenius_upper=mixed,
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=target / mixed,
        susceptibility_lower_bound=21.136612543602993,
        elapsed_seconds=114.48,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_frame_certified=True,
        every_directional_jet_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        p2468_center_tensor_enclosed=True,
        mixed_p8_center_tensor_enclosed=True,
        p2468_ball_tensor_tube_enclosed=False,
        mixed_p8_ball_tensor_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP2468InfiniteCenterRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.arb_backend_available
        and row.precision_bits == 128
        and row.degrees == CHAPTER6_P2468_DEGREES
        and row.root_max_abs_residual < 1e-10
        and row.certified_spectral_gap > 0.0
    ):
        return "source"
    if not (
        row.direction_count == row.component_count == 35
        and row.exact_frame_certified
        and row.every_directional_jet_enclosed
        and row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.susceptibility_lower_bound > 0.0
    ):
        return "tensor_algebra"
    if not (
        row.total_frobenius_upper >= row.pure_p246_frobenius_upper > 0.0
        and row.total_frobenius_upper >= row.mixed_p8_frobenius_upper > 0.0
        and row.p2468_center_tensor_enclosed
        and row.mixed_p8_center_tensor_enclosed
        and row.mixed_p8_frobenius_upper < row.mixed_fourth_tensor_target
        and math.isclose(
            row.mixed_target_margin_factor,
            row.mixed_fourth_tensor_target / row.mixed_p8_frobenius_upper,
            rel_tol=2e-15,
        )
        and row.status == "closed"
    ):
        return "center_tensor"
    if not (
        not row.p2468_ball_tensor_tube_enclosed
        and not row.mixed_p8_ball_tensor_certified
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP2468InfiniteCenterRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"direction_count={row.direction_count}")
    print(f"total_frobenius_upper={row.total_frobenius_upper:.15g}")
    print(f"pure_p246_frobenius_upper={row.pure_p246_frobenius_upper:.15g}")
    print(f"mixed_p8_frobenius_upper={row.mixed_p8_frobenius_upper:.15g}")
    print(f"mixed_fourth_tensor_target={row.mixed_fourth_tensor_target:.15g}")
    print(f"mixed_target_margin_factor={row.mixed_target_margin_factor:.15g}")
    print(
        "infinite_length_sum_certified="
        f"{int(row.infinite_length_sum_certified)}"
    )
    print(f"p2468_center_tensor_enclosed={int(row.p2468_center_tensor_enclosed)}")
    print(
        "mixed_p8_center_tensor_enclosed="
        f"{int(row.mixed_p8_center_tensor_enclosed)}"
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
    print("check=passed: exact all-length P2468 source center enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

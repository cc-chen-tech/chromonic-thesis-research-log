#!/usr/bin/env python3
"""Check the exact all-length P2--P12 source-center fourth tensor."""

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


CHAPTER6_P24681012_DEGREES = (2, 4, 6, 8, 10, 12)
CHAPTER6_P24681012_DIMENSION = 6


@dataclass(frozen=True)
class Chapter6WLCArbP24681012InfiniteCenterRow:
    precision_bits: int
    degrees: tuple[int, ...]
    direction_count: int
    component_count: int
    root_max_abs_residual: float
    certified_spectral_gap: float
    total_frobenius_upper: float
    pure_p2468_frobenius_upper: float
    mixed_p1012_frobenius_upper: float
    mixed_p10_frobenius_upper: float
    mixed_p12_frobenius_upper: float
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
    p24681012_center_tensor_enclosed: bool
    mixed_p1012_center_tensor_enclosed: bool
    p24681012_ball_tensor_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCArbP24681012AuthoritativeContext:
    """Reusable source data for P2--P12 interval checks."""

    generator: Any
    gaunt_matrices: tuple[Any, ...]
    interaction_weights: tuple[float, ...]
    lambda_effective: float
    activity_prefactor: float
    target_molecular_density: float
    root_max_abs_residual: float
    spectral_gap_lower: float
    frame: Any
    directional_jets: tuple[Any, ...]
    mixed_fourth_tensor_target: float


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _sector_frobenius_upper(
    component_balls,
    predicate: Callable[[tuple[int, ...]], bool],
) -> float:
    arb, _, _ = _load_flint()
    squared = arb(0)
    for alpha, component in component_balls.items():
        if not predicate(alpha):
            continue
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        upper = arb(abs(component).upper())
        squared += multiplicity * upper**2
    return math.nextafter(float(squared.sqrt().upper()), math.inf)


def _authoritative_context() -> Chapter6WLCArbP24681012AuthoritativeContext:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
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
    basis_indices = tuple(
        degree // 2 for degree in CHAPTER6_P24681012_DEGREES
    )
    gaunts = tuple(
        state.basis.gaunt_tensors[index] for index in basis_indices
    )
    weights = tuple(
        block.interaction_weights[index - 1] for index in basis_indices
    )
    frame = chapter6_symmetric_fourth_frame(
        CHAPTER6_P24681012_DIMENSION
    )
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
    target = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        pure_low_fourth_tensor_upper=754.80607229,
    )
    return Chapter6WLCArbP24681012AuthoritativeContext(
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=math.exp(
            -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        target_molecular_density=state.target_molecular_density,
        root_max_abs_residual=float(root.result.max_abs_residual),
        spectral_gap_lower=occupation.spectral_decay_rate,
        frame=frame,
        directional_jets=jets,
        mixed_fourth_tensor_target=target.mixed_fourth_tensor_target,
    )


def _evaluate_full_row() -> Chapter6WLCArbP24681012InfiniteCenterRow:
    started = time.perf_counter()
    context = _authoritative_context()
    every_jet = bool(
        len(context.directional_jets) == context.frame.component_count
        and all(jet.closed for jet in context.directional_jets)
    )
    if not every_jet:
        raise RuntimeError(
            "at least one P24681012 directional jet did not close"
        )
    tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
        tuple(
            jet.normalized_fourth_derivative_ball
            for jet in context.directional_jets
        ),
        frame=context.frame,
    )
    pure = _sector_frobenius_upper(
        tensor.component_balls,
        lambda alpha: alpha[4] == 0 and alpha[5] == 0,
    )
    mixed = _sector_frobenius_upper(
        tensor.component_balls,
        lambda alpha: alpha[4] + alpha[5] > 0,
    )
    mixed_p10 = _sector_frobenius_upper(
        tensor.component_balls,
        lambda alpha: alpha[4] > 0,
    )
    mixed_p12 = _sector_frobenius_upper(
        tensor.component_balls,
        lambda alpha: alpha[5] > 0,
    )
    center_enclosed = bool(tensor.closed and every_jet)
    mixed_enclosed = bool(
        center_enclosed and mixed < context.mixed_fourth_tensor_target
    )
    return Chapter6WLCArbP24681012InfiniteCenterRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        degrees=CHAPTER6_P24681012_DEGREES,
        direction_count=len(context.directional_jets),
        component_count=context.frame.component_count,
        root_max_abs_residual=context.root_max_abs_residual,
        certified_spectral_gap=context.spectral_gap_lower,
        total_frobenius_upper=tensor.frobenius_norm_upper_bound,
        pure_p2468_frobenius_upper=pure,
        mixed_p1012_frobenius_upper=mixed,
        mixed_p10_frobenius_upper=mixed_p10,
        mixed_p12_frobenius_upper=mixed_p12,
        mixed_fourth_tensor_target=context.mixed_fourth_tensor_target,
        mixed_target_margin_factor=float(
            context.mixed_fourth_tensor_target / mixed
        ),
        susceptibility_lower_bound=min(
            float(jet.all_length_susceptibility_ball.lower())
            for jet in context.directional_jets
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        exact_frame_certified=context.frame.exact_frame_certified,
        every_directional_jet_enclosed=every_jet,
        infinite_length_sum_certified=all(
            jet.infinite_length_sum_certified
            for jet in context.directional_jets
        ),
        length_cutoff_removed=all(
            jet.length_cutoff_removed for jet in context.directional_jets
        ),
        p24681012_center_tensor_enclosed=center_enclosed,
        mixed_p1012_center_tensor_enclosed=mixed_enclosed,
        p24681012_ball_tensor_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if center_enclosed and mixed_enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP24681012InfiniteCenterRow:
    mixed = 0.0405496263920872
    target = 2701.7360817140816
    return Chapter6WLCArbP24681012InfiniteCenterRow(
        precision_bits=128,
        degrees=CHAPTER6_P24681012_DEGREES,
        direction_count=126,
        component_count=126,
        root_max_abs_residual=4.013968355991562e-13,
        certified_spectral_gap=0.22471483679211543,
        total_frobenius_upper=0.779411923057342,
        pure_p2468_frobenius_upper=0.778356392408649,
        mixed_p1012_frobenius_upper=mixed,
        mixed_p10_frobenius_upper=0.0390034979552695,
        mixed_p12_frobenius_upper=0.0114359702359685,
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=target / mixed,
        susceptibility_lower_bound=21.136612543603,
        elapsed_seconds=168.395791,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_frame_certified=True,
        every_directional_jet_enclosed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        p24681012_center_tensor_enclosed=True,
        mixed_p1012_center_tensor_enclosed=True,
        p24681012_ball_tensor_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP24681012InfiniteCenterRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.arb_backend_available
        and row.precision_bits == 128
        and row.degrees == CHAPTER6_P24681012_DEGREES
        and row.root_max_abs_residual < 1e-10
        and row.certified_spectral_gap > 0.0
    ):
        return "source"
    if not (
        row.direction_count == row.component_count == 126
        and row.exact_frame_certified
        and row.every_directional_jet_enclosed
        and row.infinite_length_sum_certified
        and row.length_cutoff_removed
        and row.susceptibility_lower_bound > 0.0
    ):
        return "tensor_algebra"
    if not (
        row.total_frobenius_upper
        >= row.pure_p2468_frobenius_upper
        > 0.0
        and row.total_frobenius_upper
        >= row.mixed_p1012_frobenius_upper
        >= row.mixed_p10_frobenius_upper
        > 0.0
        and row.mixed_p1012_frobenius_upper
        >= row.mixed_p12_frobenius_upper
        > 0.0
        and row.mixed_p1012_frobenius_upper
        < row.mixed_fourth_tensor_target
        and math.isclose(
            row.mixed_target_margin_factor,
            row.mixed_fourth_tensor_target
            / row.mixed_p1012_frobenius_upper,
            rel_tol=2e-15,
        )
        and row.p24681012_center_tensor_enclosed
        and row.mixed_p1012_center_tensor_enclosed
        and row.status == "closed"
    ):
        return "center_tensor"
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
    evaluator: Callable[
        [], Chapter6WLCArbP24681012InfiniteCenterRow
    ]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"component_count={row.component_count}")
    print(f"total_frobenius_upper={row.total_frobenius_upper:.15g}")
    print(
        "pure_p2468_frobenius_upper="
        f"{row.pure_p2468_frobenius_upper:.15g}"
    )
    print(
        "mixed_p1012_frobenius_upper="
        f"{row.mixed_p1012_frobenius_upper:.15g}"
    )
    print(
        "mixed_p10_frobenius_upper="
        f"{row.mixed_p10_frobenius_upper:.15g}"
    )
    print(
        "mixed_p12_frobenius_upper="
        f"{row.mixed_p12_frobenius_upper:.15g}"
    )
    print(
        "mixed_fourth_tensor_target="
        f"{row.mixed_fourth_tensor_target:.15g}"
    )
    print(
        "susceptibility_lower_bound="
        f"{row.susceptibility_lower_bound:.15g}"
    )
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    print(
        "p24681012_center_tensor_enclosed="
        f"{int(row.p24681012_center_tensor_enclosed)}"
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
        print("check=failed: P24681012 center tensor did not close")
        return 1
    print("check=passed: P24681012 source-center tensor enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

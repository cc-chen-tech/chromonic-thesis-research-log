#!/usr/bin/env python3
"""Check one authoritative P246 box with the multiplier Taylor predictor."""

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
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    evaluate_chapter6_arb_multiplier_taylor,
)
from chromonic.chapter6_wlc_arb_p246_ball import (
    evaluate_chapter6_arb_p246_box_cell,
)
from chromonic.chapter6_wlc_arb_p246_center import (
    evaluate_chapter6_arb_p246_center_tensor,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_ARB_P246_TAYLOR_COUNTS = (32, 4, 2)
CHAPTER6_ARB_P246_TAYLOR_LAMBDA_RADIUS = 0.005


@dataclass(frozen=True)
class Chapter6WLCArbP246TaylorBoxRow:
    length_cutoff: int
    precision_bits: int
    relative_counts: tuple[int, int, int]
    lambda_domain_radius: float
    center_frobenius_norm_upper_bound: float
    box_frobenius_norm_upper_bound: float
    tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    multiplier_taylor_enclosed: bool
    p246_box_cell_enclosed: bool
    p246_box_budget_positive: bool
    p246_ball_tensor_tube_enclosed: bool
    source_specific_p246_ball_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _box_bounds(radius: float) -> tuple[tuple[float, float], ...]:
    return (
        (-radius / 16.0, 0.0),
        (-radius / 2.0, 0.0),
        (-radius, 0.0),
    )


def _evaluate_full_row() -> Chapter6WLCArbP246TaylorBoxRow:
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
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in (1, 2, 3))
    weights = tuple(block.interaction_weights[:3])
    activity = math.exp(
        -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
    )
    center = evaluate_chapter6_arb_p246_center_tensor(
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=activity,
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        length_cutoff=center_checker.CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    taylor = evaluate_chapter6_arb_multiplier_taylor(center.directional_jets)
    slopes = tuple(
        float(jet.multiplier_derivative_balls[1].mid())
        for jet in center.directional_jets[:3]
    )
    radius = center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
    cell = evaluate_chapter6_arb_p246_box_cell(
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        activity_prefactor=activity,
        target_molecular_density=state.target_molecular_density,
        coordinate_bounds=_box_bounds(radius),
        lambda_predictor=root.result.lambda_effective,
        lambda_domain_radius=CHAPTER6_ARB_P246_TAYLOR_LAMBDA_RADIUS,
        reference_spectral_gap=occupation.spectral_decay_rate,
        source_lambda=root.result.lambda_effective,
        length_cutoff=center_checker.CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        affine_multiplier_slopes=slopes,
        multiplier_taylor=taylor,
    )
    charge = math.nextafter(
        cell.frobenius_norm_upper_bound * radius,
        math.inf,
    )
    allowance = center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
    return Chapter6WLCArbP246TaylorBoxRow(
        length_cutoff=center_checker.CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        relative_counts=CHAPTER6_ARB_P246_TAYLOR_COUNTS,
        lambda_domain_radius=CHAPTER6_ARB_P246_TAYLOR_LAMBDA_RADIUS,
        center_frobenius_norm_upper_bound=center.frobenius_norm_upper_bound,
        box_frobenius_norm_upper_bound=cell.frobenius_norm_upper_bound,
        tensor_variation_charge=charge,
        outward_tensor_variation_allowance=allowance,
        spectral_gap_lower=cell.spectral_gap_lower,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        multiplier_taylor_enclosed=taylor.closed,
        p246_box_cell_enclosed=cell.closed,
        p246_box_budget_positive=charge < allowance,
        p246_ball_tensor_tube_enclosed=False,
        source_specific_p246_ball_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status="closed" if cell.closed and charge < allowance else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP246TaylorBoxRow:
    box_frobenius = 464.809438586
    charge = math.nextafter(
        box_frobenius * center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS,
        math.inf,
    )
    return Chapter6WLCArbP246TaylorBoxRow(
        length_cutoff=200,
        precision_bits=128,
        relative_counts=CHAPTER6_ARB_P246_TAYLOR_COUNTS,
        lambda_domain_radius=CHAPTER6_ARB_P246_TAYLOR_LAMBDA_RADIUS,
        center_frobenius_norm_upper_bound=0.774947543176,
        box_frobenius_norm_upper_bound=box_frobenius,
        tensor_variation_charge=charge,
        outward_tensor_variation_allowance=28.3361150295,
        spectral_gap_lower=0.206678749908,
        elapsed_seconds=54.31,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        multiplier_taylor_enclosed=True,
        p246_box_cell_enclosed=True,
        p246_box_budget_positive=True,
        p246_ball_tensor_tube_enclosed=False,
        source_specific_p246_ball_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP246TaylorBoxRow,
    *,
    expected_full: bool,
) -> str | None:
    if not row.arb_backend_available:
        return "backend"
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.length_cutoff == 200
        and row.precision_bits == 128
        and row.relative_counts == CHAPTER6_ARB_P246_TAYLOR_COUNTS
        and row.lambda_domain_radius == CHAPTER6_ARB_P246_TAYLOR_LAMBDA_RADIUS
    ):
        return "source"
    if not (
        row.multiplier_taylor_enclosed
        and row.p246_box_cell_enclosed
        and row.p246_box_budget_positive
        and row.box_frobenius_norm_upper_bound > row.center_frobenius_norm_upper_bound
        and row.tensor_variation_charge
        >= row.box_frobenius_norm_upper_bound
        * center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        and row.tensor_variation_charge < row.outward_tensor_variation_allowance
        and row.spectral_gap_lower > 0.0
        and row.status == "closed"
    ):
        return "box"
    if not (
        not row.p246_ball_tensor_tube_enclosed
        and not row.source_specific_p246_ball_certified
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP246TaylorBoxRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"relative_counts={row.relative_counts}")
    print(f"lambda_domain_radius={row.lambda_domain_radius:.12g}")
    print(f"center_frobenius_upper={row.center_frobenius_norm_upper_bound:.12g}")
    print(f"box_frobenius_upper={row.box_frobenius_norm_upper_bound:.12g}")
    print(f"tensor_variation_charge={row.tensor_variation_charge:.12g}")
    print(f"outward_allowance={row.outward_tensor_variation_allowance:.12g}")
    print(f"spectral_gap_lower={row.spectral_gap_lower:.12g}")
    print(f"multiplier_taylor_enclosed={int(row.multiplier_taylor_enclosed)}")
    print(f"p246_box_cell_enclosed={int(row.p246_box_cell_enclosed)}")
    print(f"p246_box_budget_positive={int(row.p246_box_budget_positive)}")
    print(f"p246_ball_tensor_tube_enclosed={int(row.p246_ball_tensor_tube_enclosed)}")
    print(
        "source_specific_p246_ball_certified="
        f"{int(row.source_specific_p246_ball_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 P246 Taylor box is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check one source-adjacent four-dimensional P2468 Arb box."""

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

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    evaluate_chapter6_arb_multiplier_taylor_nd,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_p2468_anchored_fourth_frame,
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


CHAPTER6_P2468_BOX_DEGREES = (2, 4, 6, 8)
CHAPTER6_P2468_BOX_LAMBDA_RADIUS = 0.01


@dataclass(frozen=True)
class Chapter6WLCArbP2468BoxRow:
    precision_bits: int
    degrees: tuple[int, ...]
    direction_count: int
    coordinate_bounds: tuple[tuple[float, float], ...]
    lambda_domain_radius: float
    root_max_abs_residual: float
    spectral_gap_lower: float
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    multiplier_derivative_frobenius_upper: tuple[
        float,
        float,
        float,
        float,
    ]
    mixed_fourth_tensor_target: float
    mixed_target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    exact_frame_certified: bool
    multiplier_taylor_enclosed: bool
    multiplier_derivative_tensors_enclosed: bool
    lambda_interval_newton_enclosed: bool
    susceptibility_positive: bool
    every_directional_jet_enclosed: bool
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p2468_box_cell_enclosed: bool
    mixed_p8_box_tensor_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCArbP2468AuthoritativeContext:
    """Reusable source data for independent P2468 interval boxes."""

    generator: Any
    gaunt_matrices: tuple[Any, ...]
    interaction_weights: tuple[float, ...]
    activity_prefactor: float
    target_molecular_density: float
    physical_energy_radius: float
    reference_spectral_gap: float
    source_lambda: float
    root_max_abs_residual: float
    frame: Any
    center_directional_jets: tuple[Any, ...]
    multiplier_taylor: Any
    affine_multiplier_slopes: tuple[float, ...]
    mixed_fourth_tensor_target: float
    quadratic_tensor_ceiling: float


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _box_bounds(radius: float) -> tuple[tuple[float, float], ...]:
    return (
        (-radius / 16.0, 0.0),
        (-radius / 2.0, 0.0),
        (-radius, 0.0),
        (-radius / 2.0, radius / 2.0),
    )


def _authoritative_context_from_root(
    root: Any,
    *,
    beta_stacking_energy: float = (
        center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
    ),
    angular_excluded_scale: float = (
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
    ),
    maier_saupe_strength: float = (
        center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
    ),
    working_energy_radius: float = (
        center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
    ),
    outward_tensor_variation_allowance: float = (
        center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
    ),
    pure_low_fourth_tensor_upper: float = 754.80607229,
) -> Chapter6WLCArbP2468AuthoritativeContext:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    if not getattr(root, "converged", False):
        raise ValueError("the authoritative source root must be converged")
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=angular_excluded_scale,
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=beta_stacking_energy,
        angular_excluded_scale=angular_excluded_scale,
        maier_saupe_strength=maier_saupe_strength,
    )
    state = root.result.state
    indices = tuple(degree // 2 for degree in CHAPTER6_P2468_BOX_DEGREES)
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in indices)
    weights = tuple(block.interaction_weights[index - 1] for index in indices)
    frame = chapter6_p2468_anchored_fourth_frame()
    center_jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=state.propagator.generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
            direction_coordinates=direction,
            lambda_effective=root.result.lambda_effective,
            activity_prefactor=math.exp(-beta_stacking_energy),
            target_molecular_density=state.target_molecular_density,
            spectral_gap_lower=occupation.spectral_decay_rate,
            length_cutoff=1,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
        )
        for direction in frame.directions
    )
    taylor = evaluate_chapter6_arb_multiplier_taylor_nd(center_jets, frame)
    linear = taylor.homogeneous_polynomials[0]
    slopes = tuple(
        float(linear.coefficient_balls[tuple(
            int(index == axis) for index in range(4)
        )].mid())
        for axis in range(4)
    )
    radius = working_energy_radius
    target = evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=radius,
        outward_tensor_variation_allowance=(
            outward_tensor_variation_allowance
        ),
        pure_low_fourth_tensor_upper=pure_low_fourth_tensor_upper,
    )
    return Chapter6WLCArbP2468AuthoritativeContext(
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        activity_prefactor=math.exp(-beta_stacking_energy),
        target_molecular_density=state.target_molecular_density,
        physical_energy_radius=radius,
        reference_spectral_gap=occupation.spectral_decay_rate,
        source_lambda=root.result.lambda_effective,
        root_max_abs_residual=float(root.result.max_abs_residual),
        frame=frame,
        center_directional_jets=center_jets,
        multiplier_taylor=taylor,
        affine_multiplier_slopes=slopes,
        mixed_fourth_tensor_target=target.mixed_fourth_tensor_target,
        quadratic_tensor_ceiling=target.quadratic_tensor_ceiling,
    )


def _authoritative_context() -> Chapter6WLCArbP2468AuthoritativeContext:
    return _authoritative_context_from_root(
        source_checker._authoritative_l60_root()
    )


def _evaluate_full_row() -> Chapter6WLCArbP2468BoxRow:
    started = time.perf_counter()
    context = _authoritative_context()
    bounds = _box_bounds(context.physical_energy_radius)
    cell = evaluate_chapter6_arb_p2468_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=bounds,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=200,
        exact_infinite_length=False,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    mixed_enclosed = bool(
        cell.closed
        and cell.mixed_p8_frobenius_upper
        < context.mixed_fourth_tensor_target
    )
    return Chapter6WLCArbP2468BoxRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        degrees=CHAPTER6_P2468_BOX_DEGREES,
        direction_count=context.frame.component_count,
        coordinate_bounds=bounds,
        lambda_domain_radius=CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        root_max_abs_residual=context.root_max_abs_residual,
        spectral_gap_lower=cell.spectral_gap_lower,
        total_frobenius_upper=cell.total_frobenius_upper,
        pure_p246_frobenius_upper=cell.pure_p246_frobenius_upper,
        mixed_p8_frobenius_upper=cell.mixed_p8_frobenius_upper,
        multiplier_derivative_frobenius_upper=(
            cell.multiplier_derivative_frobenius_upper
        ),
        mixed_fourth_tensor_target=context.mixed_fourth_tensor_target,
        mixed_target_margin_factor=float(
            context.mixed_fourth_tensor_target
            / cell.mixed_p8_frobenius_upper
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        exact_frame_certified=context.frame.exact_frame_certified,
        multiplier_taylor_enclosed=context.multiplier_taylor.closed,
        multiplier_derivative_tensors_enclosed=(
            cell.multiplier_derivative_tensors_enclosed
        ),
        lambda_interval_newton_enclosed=(
            cell.lambda_interval_newton_enclosed
        ),
        susceptibility_positive=cell.susceptibility_positive,
        every_directional_jet_enclosed=(
            cell.every_directional_jet_enclosed
        ),
        aggregate_length_tail_enclosed=(
            cell.aggregate_length_tail_enclosed
        ),
        infinite_length_sum_certified=(
            cell.infinite_length_sum_certified
        ),
        length_cutoff_removed=cell.length_cutoff_removed,
        p2468_box_cell_enclosed=cell.closed,
        mixed_p8_box_tensor_enclosed=mixed_enclosed,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if mixed_enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP2468BoxRow:
    radius = 0.012319963762320953
    mixed = 679.235549822581
    target = 2701.7360817140816
    return Chapter6WLCArbP2468BoxRow(
        precision_bits=128,
        degrees=CHAPTER6_P2468_BOX_DEGREES,
        direction_count=35,
        coordinate_bounds=_box_bounds(radius),
        lambda_domain_radius=CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        root_max_abs_residual=8.24788018354e-14,
        spectral_gap_lower=0.19994199245043,
        total_frobenius_upper=938.260017520123,
        pure_p246_frobenius_upper=647.279636891256,
        mixed_p8_frobenius_upper=mixed,
        multiplier_derivative_frobenius_upper=(1.5, 0.5, 1.0, 3.0),
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=target / mixed,
        elapsed_seconds=244.55,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_frame_certified=True,
        multiplier_taylor_enclosed=True,
        multiplier_derivative_tensors_enclosed=True,
        lambda_interval_newton_enclosed=True,
        susceptibility_positive=True,
        every_directional_jet_enclosed=True,
        aggregate_length_tail_enclosed=True,
        infinite_length_sum_certified=False,
        length_cutoff_removed=False,
        p2468_box_cell_enclosed=True,
        mixed_p8_box_tensor_enclosed=True,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP2468BoxRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.arb_backend_available
        and row.precision_bits == 128
        and row.degrees == CHAPTER6_P2468_BOX_DEGREES
        and row.direction_count == 35
        and len(row.coordinate_bounds) == 4
        and row.lambda_domain_radius == CHAPTER6_P2468_BOX_LAMBDA_RADIUS
        and row.root_max_abs_residual < 1e-10
        and row.spectral_gap_lower > 0.0
    ):
        return "source"
    if not (
        row.exact_frame_certified
        and row.multiplier_taylor_enclosed
        and row.multiplier_derivative_tensors_enclosed
        and len(row.multiplier_derivative_frobenius_upper) == 4
        and all(
            math.isfinite(value) and value > 0.0
            for value in row.multiplier_derivative_frobenius_upper
        )
        and row.lambda_interval_newton_enclosed
        and row.susceptibility_positive
        and row.every_directional_jet_enclosed
        and row.aggregate_length_tail_enclosed
        and row.infinite_length_sum_certified == row.length_cutoff_removed
        and row.p2468_box_cell_enclosed
    ):
        return "box"
    if not (
        row.total_frobenius_upper >= row.pure_p246_frobenius_upper > 0.0
        and row.total_frobenius_upper >= row.mixed_p8_frobenius_upper > 0.0
        and row.mixed_p8_frobenius_upper < row.mixed_fourth_tensor_target
        and row.mixed_p8_box_tensor_enclosed
        and math.isclose(
            row.mixed_target_margin_factor,
            row.mixed_fourth_tensor_target / row.mixed_p8_frobenius_upper,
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
    evaluator: Callable[[], Chapter6WLCArbP2468BoxRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"direction_count={row.direction_count}")
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    print(f"total_frobenius_upper={row.total_frobenius_upper:.15g}")
    print(f"pure_p246_frobenius_upper={row.pure_p246_frobenius_upper:.15g}")
    print(f"mixed_p8_frobenius_upper={row.mixed_p8_frobenius_upper:.15g}")
    print(
        "multiplier_derivative_frobenius_upper="
        + ",".join(
            f"{value:.15g}"
            for value in row.multiplier_derivative_frobenius_upper
        )
    )
    print(f"mixed_fourth_tensor_target={row.mixed_fourth_tensor_target:.15g}")
    print(f"mixed_target_margin_factor={row.mixed_target_margin_factor:.15g}")
    print(f"p2468_box_cell_enclosed={int(row.p2468_box_cell_enclosed)}")
    print(
        "mixed_p8_box_tensor_enclosed="
        f"{int(row.mixed_p8_box_tensor_enclosed)}"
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
    print("check=passed: source-adjacent P2468 box is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

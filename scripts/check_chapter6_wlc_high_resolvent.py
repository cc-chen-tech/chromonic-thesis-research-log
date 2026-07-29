#!/usr/bin/env python3
"""Check the conditional diffusion-weighted Chapter 6 high resolvent."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_wlc_high_resolvent_bound,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)


@dataclass(frozen=True)
class Chapter6WLCHighResolventRow:
    maximum_degree: int
    next_even_degree: int
    persistence_length: float
    root_max_abs_residual: float
    diffusion_floor: float
    exact_gap_lower: float
    operator_ball_radius: float
    uniform_gap_lower: float
    contour_radius: float
    high_block_margin_lower: float
    low_high_coupling_norm_upper: float
    full_resolvent_norm_upper: float
    bare_high_resolvent_norm_upper: float
    high_row_resolvent_norm_upper: float
    high_projector_row_norm_upper: float
    authoritative_source_evaluated: bool
    diffusion_dominated: bool
    operator_ball_enclosed: bool
    high_block_resolvent_closed: bool
    conditional_only: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCHighResolventRow:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=int(state.basis.maximum_degree),
        field_coefficients=state.field_coefficients,
        molecular_density=state.target_molecular_density,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        persistence_length=state.propagator.persistence_length,
        lambda_effective=root.result.lambda_effective,
    )
    full_embedding = math.sqrt(
        2.0
        * center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        * state.target_molecular_density
    )
    operator_radius = float(
        full_embedding
        * center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
    )
    result = evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        operator_ball_radius=operator_radius,
    )
    return Chapter6WLCHighResolventRow(
        maximum_degree=result.maximum_degree,
        next_even_degree=result.next_even_degree,
        persistence_length=result.persistence_length,
        root_max_abs_residual=float(root.result.max_abs_residual),
        diffusion_floor=result.diffusion_floor,
        exact_gap_lower=result.exact_gap_lower,
        operator_ball_radius=result.operator_ball_radius,
        uniform_gap_lower=result.uniform_gap_lower,
        contour_radius=result.contour_radius,
        high_block_margin_lower=result.high_block_margin_lower,
        low_high_coupling_norm_upper=result.low_high_coupling_norm_upper,
        full_resolvent_norm_upper=result.full_resolvent_norm_upper,
        bare_high_resolvent_norm_upper=result.bare_high_resolvent_norm_upper,
        high_row_resolvent_norm_upper=(
            result.high_row_resolvent_norm_upper
        ),
        high_projector_row_norm_upper=(
            result.high_projector_row_norm_upper
        ),
        authoritative_source_evaluated=True,
        diffusion_dominated=result.diffusion_dominated,
        operator_ball_enclosed=result.operator_ball_enclosed,
        high_block_resolvent_closed=result.high_block_resolvent_closed,
        conditional_only=result.conditional_only,
        continuum_source_enclosed=result.continuum_source_enclosed,
        continuum_coercivity=result.continuum_coercivity,
        status="closed" if result.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCHighResolventRow:
    return Chapter6WLCHighResolventRow(
        maximum_degree=60,
        next_even_degree=62,
        persistence_length=10.0,
        root_max_abs_residual=8.24788018354e-14,
        diffusion_floor=195.3,
        exact_gap_lower=0.5171265456753268,
        operator_ball_radius=0.025,
        uniform_gap_lower=0.4671265456753268,
        contour_radius=0.2335632728376634,
        high_block_margin_lower=193.98076871127884,
        low_high_coupling_norm_upper=0.9906623666582158,
        full_resolvent_norm_upper=4.281495064915636,
        bare_high_resolvent_norm_upper=0.005155150207123887,
        high_row_resolvent_norm_upper=0.027020802467518173,
        high_projector_row_norm_upper=0.006311067059013555,
        authoritative_source_evaluated=False,
        diffusion_dominated=True,
        operator_ball_enclosed=True,
        high_block_resolvent_closed=True,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCHighResolventRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.persistence_length,
        row.root_max_abs_residual,
        row.diffusion_floor,
        row.exact_gap_lower,
        row.operator_ball_radius,
        row.uniform_gap_lower,
        row.contour_radius,
        row.high_block_margin_lower,
        row.low_high_coupling_norm_upper,
        row.full_resolvent_norm_upper,
        row.bare_high_resolvent_norm_upper,
        row.high_row_resolvent_norm_upper,
        row.high_projector_row_norm_upper,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.maximum_degree == 60
        and row.next_even_degree == 62
        and row.persistence_length == 10.0
        and row.root_max_abs_residual < 1e-10
    ):
        return "source"
    if not (
        math.isclose(
            row.diffusion_floor,
            row.next_even_degree * (row.next_even_degree + 1.0)
            / (2.0 * row.persistence_length),
            rel_tol=2e-15,
        )
        and math.isclose(
            row.uniform_gap_lower,
            row.exact_gap_lower - 2.0 * row.operator_ball_radius,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.full_resolvent_norm_upper,
            1.0 / row.contour_radius,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.bare_high_resolvent_norm_upper,
            1.0 / row.high_block_margin_lower,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.high_projector_row_norm_upper,
            row.contour_radius * row.high_row_resolvent_norm_upper,
            rel_tol=2e-15,
        )
    ):
        return "identity"
    if not (
        row.diffusion_dominated
        and row.operator_ball_enclosed
        and row.high_block_resolvent_closed
        and row.high_block_margin_lower > 0.0
        and row.high_row_resolvent_norm_upper
        >= row.bare_high_resolvent_norm_upper
    ):
        return "high_resolvent"
    if not (
        row.conditional_only
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCHighResolventRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"diffusion_floor={row.diffusion_floor:.12g}")
    print(f"exact_gap_lower={row.exact_gap_lower:.12g}")
    print(f"operator_ball_radius={row.operator_ball_radius:.12g}")
    print(f"uniform_gap_lower={row.uniform_gap_lower:.12g}")
    print(f"contour_radius={row.contour_radius:.12g}")
    print(f"high_block_margin_lower={row.high_block_margin_lower:.12g}")
    print(
        "low_high_coupling_norm_upper="
        f"{row.low_high_coupling_norm_upper:.12g}"
    )
    print(
        "high_row_resolvent_norm_upper="
        f"{row.high_row_resolvent_norm_upper:.12g}"
    )
    print(
        "high_projector_row_norm_upper="
        f"{row.high_projector_row_norm_upper:.12g}"
    )
    print(
        "high_block_resolvent_closed="
        f"{int(row.high_block_resolvent_closed)}"
    )
    print(f"conditional_only={int(row.conditional_only)}")
    print(
        "continuum_source_enclosed="
        f"{int(row.continuum_source_enclosed)}"
    )
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    if failed is not None:
        print(f"first_failed_gate={failed}")
        print("check=failed: Chapter 6 high resolvent did not close")
        return 1
    print("check=passed: conditional Chapter 6 high resolvent closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

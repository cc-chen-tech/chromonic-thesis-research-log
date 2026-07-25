#!/usr/bin/env python3
"""Refine the finite-angular correlated P10 response at the source center."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_center_tensor,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_P10_PROJECTION_REFINEMENT = (60, 80, 100, 120)
CHAPTER6_P10_DEGREE = 10


@dataclass(frozen=True)
class Chapter6WLCP10ProjectionRefinementRow:
    maximum_degree: int
    matrix_dimension: int
    precision_bits: int
    root_max_abs_residual: float
    spectral_gap_lower: float
    fixed_slot_cubic_frobenius_upper: float
    embedded_fourth_frobenius_upper: float
    maximum_directional_response_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    center_multiplier_jets_enclosed: bool
    p10_direction_input_enclosed: bool
    p10_center_tensor_enclosed: bool
    p10_center_budget_positive: bool
    finite_angular_projection_only: bool
    source_center_only: bool
    projection_exterior_error_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _refined_roots() -> tuple[object, ...]:
    roots = []
    previous_field: np.ndarray | None = None
    for maximum_degree in CHAPTER6_P10_PROJECTION_REFINEMENT:
        if maximum_degree == 60:
            root = source_checker._authoritative_l60_root()
        else:
            if previous_field is None:
                raise RuntimeError("the L60 continuation seed is missing")
            seed = np.zeros(maximum_degree // 2, dtype=float)
            seed[: len(previous_field)] = previous_field
            root = source_checker._solve_refined_root(maximum_degree, seed)
        if not root.converged:
            raise RuntimeError(
                f"the L{maximum_degree} source root did not converge"
            )
        roots.append(root)
        previous_field = np.asarray(
            root.result.state.field_coefficients,
            dtype=float,
        )
    return tuple(roots)


def _evaluate_root(
    root: object,
) -> Chapter6WLCP10ProjectionRefinementRow:
    started = time.perf_counter()
    context = box_checker._authoritative_context_from_root(root)
    state = root.result.state
    maximum_degree = int(state.basis.maximum_degree)
    cubic_frame = chapter6_p2468_anchored_cubic_frame()
    jet_by_direction = dict(
        zip(context.frame.directions, context.center_directional_jets)
    )
    if any(direction not in jet_by_direction for direction in cubic_frame.directions):
        raise RuntimeError("the cubic frame is not anchored in the center frame")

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
    p10_index = CHAPTER6_P10_DEGREE // 2
    p10_gaunt = np.asarray(
        state.basis.gaunt_tensors[p10_index],
        dtype=float,
    )
    p10_weight = float(block.interaction_weights[p10_index - 1])

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        generator_ball = _arb_matrix_from_binary64(
            np.asarray(state.propagator.generator, dtype=float),
            arb_mat,
        )
        gaunt_balls = tuple(
            _arb_matrix_from_binary64(
                np.asarray(matrix, dtype=float),
                arb_mat,
            )
            for matrix in context.gaunt_matrices
        )
        weight_roots = tuple(
            chapter6_enclose_binary64(weight).sqrt()
            for weight in context.interaction_weights
        )
        common_directions = []
        multiplier_families = []
        for direction in cubic_frame.directions:
            norm = arb(sum(entry * entry for entry in direction)).sqrt()
            direction_ball = arb_mat(
                generator_ball.nrows(),
                generator_ball.ncols(),
            )
            for coordinate, gaunt_ball, weight_root in zip(
                direction,
                gaunt_balls,
                weight_roots,
            ):
                direction_ball += (
                    gaunt_ball
                    * (-arb(coordinate) * weight_root / norm)
                )
            common_directions.append(direction_ball)
            multiplier_families.append(
                tuple(
                    jet_by_direction[direction].multiplier_coefficient_balls[
                        :4
                    ]
                )
            )

        high_direction = (
            _arb_matrix_from_binary64(p10_gaunt, arb_mat)
            * (-chapter6_enclose_binary64(p10_weight).sqrt())
        )
        high_input = bool(
            all(
                high_direction[row, column].is_finite()
                for row in range(high_direction.nrows())
                for column in range(high_direction.ncols())
            )
        )
        correlated = (
            evaluate_chapter6_arb_correlated_one_high_center_tensor(
                generator_ball=generator_ball,
                common_direction_balls=tuple(common_directions),
                multiplier_coefficient_families=tuple(multiplier_families),
                high_direction_ball=high_direction,
                activity_ball=chapter6_enclose_binary64(
                    context.activity_prefactor
                ),
                molecular_density_ball=chapter6_enclose_binary64(
                    context.target_molecular_density
                ),
                spectral_gap_lower=context.reference_spectral_gap,
                frame=cubic_frame,
                precision_bits=(
                    center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                ),
            )
        )
    finally:
        ctx.prec = previous

    upper = correlated.embedded_fourth_frobenius_upper
    target = context.mixed_fourth_tensor_target
    budget = bool(upper < target)
    multiplier_enclosed = bool(
        context.multiplier_taylor.closed
        and all(jet.closed for jet in context.center_directional_jets)
    )
    enclosed = bool(multiplier_enclosed and high_input and correlated.closed)
    return Chapter6WLCP10ProjectionRefinementRow(
        maximum_degree=maximum_degree,
        matrix_dimension=maximum_degree // 2 + 1,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        root_max_abs_residual=float(root.result.max_abs_residual),
        spectral_gap_lower=context.reference_spectral_gap,
        fixed_slot_cubic_frobenius_upper=(
            correlated.tensor.frobenius_norm_upper_bound
        ),
        embedded_fourth_frobenius_upper=upper,
        maximum_directional_response_upper=(
            correlated.maximum_directional_response_upper
        ),
        mixed_fourth_target=target,
        target_margin_factor=float(target / upper),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        center_multiplier_jets_enclosed=multiplier_enclosed,
        p10_direction_input_enclosed=high_input,
        p10_center_tensor_enclosed=correlated.closed,
        p10_center_budget_positive=budget,
        finite_angular_projection_only=True,
        source_center_only=True,
        projection_exterior_error_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_full_rows() -> tuple[Chapter6WLCP10ProjectionRefinementRow, ...]:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    return tuple(_evaluate_root(root) for root in _refined_roots())


def _evaluate_smoke_rows() -> tuple[Chapter6WLCP10ProjectionRefinementRow, ...]:
    target = 2701.73608171408
    upper = 1000.0
    return (
        Chapter6WLCP10ProjectionRefinementRow(
            maximum_degree=60,
            matrix_dimension=31,
            precision_bits=128,
            root_max_abs_residual=8e-14,
            spectral_gap_lower=0.5,
            fixed_slot_cubic_frobenius_upper=upper / 2.0,
            embedded_fourth_frobenius_upper=upper,
            maximum_directional_response_upper=400.0,
            mixed_fourth_target=target,
            target_margin_factor=target / upper,
            elapsed_seconds=0.0,
            arb_backend_available=chapter6_arb_backend_available(),
            authoritative_source_evaluated=False,
            center_multiplier_jets_enclosed=True,
            p10_direction_input_enclosed=True,
            p10_center_tensor_enclosed=True,
            p10_center_budget_positive=True,
            finite_angular_projection_only=True,
            source_center_only=True,
            projection_exterior_error_enclosed=False,
            full_p2468_ball_enclosed=False,
            continuum_source_enclosed=False,
            continuum_coercivity=False,
            status="closed",
        ),
    )


def _failed_gate(
    rows: tuple[Chapter6WLCP10ProjectionRefinementRow, ...],
    *,
    expected_full: bool,
) -> str | None:
    expected_degrees = (
        CHAPTER6_P10_PROJECTION_REFINEMENT if expected_full else (60,)
    )
    if tuple(row.maximum_degree for row in rows) != expected_degrees:
        return "schedule"
    for row in rows:
        finite = (
            row.root_max_abs_residual,
            row.spectral_gap_lower,
            row.fixed_slot_cubic_frobenius_upper,
            row.embedded_fourth_frobenius_upper,
            row.maximum_directional_response_upper,
            row.mixed_fourth_target,
            row.target_margin_factor,
            row.elapsed_seconds,
        )
        if not (
            row.authoritative_source_evaluated == expected_full
            and (row.arb_backend_available or not expected_full)
            and row.matrix_dimension == row.maximum_degree // 2 + 1
            and row.precision_bits == 128
            and row.root_max_abs_residual >= 0.0
            and row.root_max_abs_residual < 1e-8
            and all(math.isfinite(value) and value >= 0.0 for value in finite)
            and row.spectral_gap_lower > 0.0
            and row.fixed_slot_cubic_frobenius_upper > 0.0
            and row.embedded_fourth_frobenius_upper
            >= 2.0 * row.fixed_slot_cubic_frobenius_upper
        ):
            return "source"
        if not (
            row.center_multiplier_jets_enclosed
            and row.p10_direction_input_enclosed
            and row.p10_center_tensor_enclosed
            and row.status == "closed"
        ):
            return "finite_tensor"
        if not (
            row.finite_angular_projection_only
            and row.source_center_only
            and not row.projection_exterior_error_enclosed
            and not row.full_p2468_ball_enclosed
            and not row.continuum_source_enclosed
            and not row.continuum_coercivity
        ):
            return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[
        [], tuple[Chapter6WLCP10ProjectionRefinementRow, ...]
    ]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        rows = evaluator() if evaluator is not None else (
            _evaluate_full_rows() if full else _evaluate_smoke_rows()
        )
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=source")
        print("check=failed: P10 projection refinement could not be evaluated")
        return 1
    failure = _failed_gate(rows, expected_full=full)
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: P10 projection refinement did not close")
        return 1

    print(f"mode={arguments.mode}")
    previous_upper = None
    for row in rows:
        relative_change = (
            math.nan
            if previous_upper is None
            else abs(
                row.embedded_fourth_frobenius_upper - previous_upper
            )
            / row.embedded_fourth_frobenius_upper
        )
        print(
            f"row L={row.maximum_degree:d} "
            f"gap={row.spectral_gap_lower:.15g} "
            f"fixed_slot={row.fixed_slot_cubic_frobenius_upper:.15g} "
            f"embedded={row.embedded_fourth_frobenius_upper:.15g} "
            f"relative_change={relative_change:.15g} "
            f"budget={int(row.p10_center_budget_positive)} "
            f"elapsed={row.elapsed_seconds:.6f}"
        )
        previous_upper = row.embedded_fourth_frobenius_upper
    print("finite_angular_projection_only=1")
    print("source_center_only=1")
    print("projection_exterior_error_enclosed=0")
    print("full_p2468_ball_enclosed=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: finite P10 projection-refinement tensors enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

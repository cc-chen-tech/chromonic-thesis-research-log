#!/usr/bin/env python3
"""Check the zero-high-base P2468 Taylor-Schur slice response."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_source_contraction as source_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
    evaluate_chapter6_arb_symmetric_cubic_tensor_nd,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_p2468_slice_response import (
    evaluate_chapter6_wlc_p2468_slice_response_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE = 200
CHAPTER6_SLICE_PRECISION_BITS = 128
CHAPTER6_SLICE_WORKING_ENERGY_RADIUS = 0.0045


@dataclass(frozen=True)
class Chapter6WLCP2468SliceResponseRow:
    source_maximum_degree: int
    source_residual_maximum_degree: int
    low_tensor_maximum_degree: int
    precision_bits: int
    quadratic_direction_count: int
    direction_count: int
    low_tensor_root_max_abs_residual: float
    source_energy_residual_bound: float
    center_low_response_bound: float
    center_cubic_frobenius_upper: float
    uniform_fourth_frobenius_upper: float
    working_energy_radius: float
    certified_p2468_energy_radius: float
    neighborhood_field_error_bound: float
    high_response_bound: float
    uniform_p2468_low_response_bound: float
    maximum_permitted_low_response_bound: float
    cross_response_bound: float
    schur_energy_correction_bound: float
    correction_radius_margin: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    source_sobolev_gate_closed: bool
    exact_quadratic_frame_certified: bool
    every_quadratic_directional_jet_enclosed: bool
    source_quadratic_tensor_enclosed: bool
    exact_cubic_frame_certified: bool
    every_directional_jet_enclosed: bool
    source_cubic_tensor_enclosed: bool
    depth5_artifact_verified: bool
    small_ball_high_response_enclosed: bool
    finite_angular_taylor_certified: bool
    conditional_schur_budget_verified: bool
    conditional_correction_subordinate: bool
    outward_scalar_arithmetic_certified: bool
    finite_angular_truncation_only: bool
    finite_angular_transport_certified: bool
    slice_invariance_certified: bool
    uniform_l200_low_block: bool
    nonzero_high_base_transport: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=2e-10, atol=2e-12))


def _build_row(
    *,
    low_tensor_root_max_abs_residual: float,
    source_energy_residual_bound: float,
    center_low_response_bound: float,
    center_cubic_frobenius_upper: float,
    uniform_fourth_frobenius_upper: float,
    certified_p2468_energy_radius: float,
    neighborhood_field_error_bound: float,
    high_response_bound: float,
    elapsed_seconds: float,
    authoritative_source_evaluated: bool,
    source_sobolev_gate_closed: bool,
    exact_quadratic_frame_certified: bool,
    every_quadratic_directional_jet_enclosed: bool,
    source_quadratic_tensor_enclosed: bool,
    exact_cubic_frame_certified: bool,
    every_directional_jet_enclosed: bool,
    source_cubic_tensor_enclosed: bool,
    depth5_artifact_verified: bool,
    small_ball_high_response_enclosed: bool,
) -> Chapter6WLCP2468SliceResponseRow:
    theorem = evaluate_chapter6_wlc_p2468_slice_response_bound(
        center_low_response_bound=center_low_response_bound,
        center_cubic_frobenius_upper=center_cubic_frobenius_upper,
        uniform_fourth_frobenius_upper=uniform_fourth_frobenius_upper,
        working_energy_radius=CHAPTER6_SLICE_WORKING_ENERGY_RADIUS,
        certified_p2468_energy_radius=certified_p2468_energy_radius,
        high_response_bound=high_response_bound,
        high_residual_bound=source_energy_residual_bound,
    )
    conditional_budget_verified = bool(
        source_sobolev_gate_closed
        and exact_quadratic_frame_certified
        and every_quadratic_directional_jet_enclosed
        and source_quadratic_tensor_enclosed
        and exact_cubic_frame_certified
        and every_directional_jet_enclosed
        and source_cubic_tensor_enclosed
        and depth5_artifact_verified
        and small_ball_high_response_enclosed
        and theorem.conditional_budget_verified
    )
    return Chapter6WLCP2468SliceResponseRow(
        source_maximum_degree=CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE,
        source_residual_maximum_degree=(
            CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE
        ),
        low_tensor_maximum_degree=60,
        precision_bits=CHAPTER6_SLICE_PRECISION_BITS,
        quadratic_direction_count=10,
        direction_count=20,
        low_tensor_root_max_abs_residual=float(
            low_tensor_root_max_abs_residual
        ),
        source_energy_residual_bound=float(source_energy_residual_bound),
        center_low_response_bound=float(center_low_response_bound),
        center_cubic_frobenius_upper=float(center_cubic_frobenius_upper),
        uniform_fourth_frobenius_upper=float(
            uniform_fourth_frobenius_upper
        ),
        working_energy_radius=CHAPTER6_SLICE_WORKING_ENERGY_RADIUS,
        certified_p2468_energy_radius=float(
            certified_p2468_energy_radius
        ),
        neighborhood_field_error_bound=float(
            neighborhood_field_error_bound
        ),
        high_response_bound=float(high_response_bound),
        uniform_p2468_low_response_bound=(
            theorem.uniform_p2468_low_response_bound
        ),
        maximum_permitted_low_response_bound=(
            theorem.maximum_permitted_low_response_bound
        ),
        cross_response_bound=theorem.cross_response_bound,
        schur_energy_correction_bound=(
            theorem.schur_energy_correction_bound
        ),
        correction_radius_margin=theorem.correction_radius_margin,
        elapsed_seconds=float(elapsed_seconds),
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=bool(
            authoritative_source_evaluated
        ),
        source_sobolev_gate_closed=bool(source_sobolev_gate_closed),
        exact_quadratic_frame_certified=bool(
            exact_quadratic_frame_certified
        ),
        every_quadratic_directional_jet_enclosed=bool(
            every_quadratic_directional_jet_enclosed
        ),
        source_quadratic_tensor_enclosed=bool(
            source_quadratic_tensor_enclosed
        ),
        exact_cubic_frame_certified=bool(exact_cubic_frame_certified),
        every_directional_jet_enclosed=bool(
            every_directional_jet_enclosed
        ),
        source_cubic_tensor_enclosed=bool(source_cubic_tensor_enclosed),
        depth5_artifact_verified=bool(depth5_artifact_verified),
        small_ball_high_response_enclosed=bool(
            small_ball_high_response_enclosed
        ),
        finite_angular_taylor_certified=(
            theorem.finite_angular_taylor_certified
        ),
        conditional_schur_budget_verified=(
            theorem.conditional_schur_budget_verified
        ),
        conditional_correction_subordinate=(
            theorem.conditional_correction_subordinate
        ),
        outward_scalar_arithmetic_certified=(
            theorem.outward_scalar_arithmetic_certified
        ),
        finite_angular_truncation_only=True,
        finite_angular_transport_certified=False,
        slice_invariance_certified=False,
        uniform_l200_low_block=False,
        nonzero_high_base_transport=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "conditional_budget_only"
            if conditional_budget_verified
            else "not_verified"
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCP2468SliceResponseRow:
    return _build_row(
        low_tensor_root_max_abs_residual=8.24788018354e-14,
        source_energy_residual_bound=0.0039611299337343588,
        center_low_response_bound=0.317428815924247,
        center_cubic_frobenius_upper=0.397346683393761,
        uniform_fourth_frobenius_upper=3129.08846556161,
        certified_p2468_energy_radius=0.012319963762320953,
        neighborhood_field_error_bound=0.01826304073134809,
        high_response_bound=0.00437167343111419,
        elapsed_seconds=0.0,
        authoritative_source_evaluated=False,
        source_sobolev_gate_closed=True,
        exact_quadratic_frame_certified=True,
        every_quadratic_directional_jet_enclosed=True,
        source_quadratic_tensor_enclosed=True,
        exact_cubic_frame_certified=True,
        every_directional_jet_enclosed=True,
        source_cubic_tensor_enclosed=True,
        depth5_artifact_verified=True,
        small_ball_high_response_enclosed=True,
    )


def _evaluate_full_row() -> Chapter6WLCP2468SliceResponseRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    source, _ = sobolev_checker._evaluate_authoritative_row(
        CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE,
        None,
    )
    source_closed = bool(
        sobolev_checker._failed_gate(
            source,
            expected_maximum_degree=(
                CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE
            ),
        )
        is None
    )
    low_root = source_checker._authoritative_l60_root()
    high_root = sobolev_checker._solve_refined_root(
        CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE,
        None,
    )
    occupation = evaluate_chapter6_continuum_occupation_bound(
        low_root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        low_root,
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
    state = low_root.result.state
    basis_indices = (1, 2, 3, 4)
    gaunts = tuple(
        state.basis.gaunt_tensors[index] for index in basis_indices
    )
    weights = tuple(
        block.interaction_weights[index - 1] for index in basis_indices
    )
    frame = chapter6_p2468_anchored_cubic_frame()
    jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=state.propagator.generator,
            gaunt_matrices=gaunts,
            interaction_weights=weights,
            direction_coordinates=direction,
            lambda_effective=low_root.result.lambda_effective,
            activity_prefactor=math.exp(
                -center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
            ),
            target_molecular_density=state.target_molecular_density,
            spectral_gap_lower=occupation.spectral_decay_rate,
            length_cutoff=1,
            precision_bits=CHAPTER6_SLICE_PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
        )
        for direction in frame.directions
    )
    every_jet = bool(
        len(jets) == frame.component_count and all(jet.closed for jet in jets)
    )
    if not every_jet:
        raise RuntimeError("at least one P2468 cubic direction did not close")
    quadratic_frame = chapter6_p2468_anchored_quadratic_frame()
    jets_by_direction = dict(zip(frame.directions, jets))
    quadratic_jets = tuple(
        jets_by_direction[direction]
        for direction in quadratic_frame.directions
    )
    every_quadratic_jet = bool(
        len(quadratic_jets) == quadratic_frame.component_count
        and all(jet.closed for jet in quadratic_jets)
    )
    if not every_quadratic_jet:
        raise RuntimeError(
            "at least one P2468 quadratic direction did not close"
        )
    quadratic = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(
            jet.normalized_second_derivative_ball
            for jet in quadratic_jets
        ),
        frame=quadratic_frame,
    )
    cubic = evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
        tuple(jet.normalized_third_derivative_ball for jet in jets),
        frame=frame,
    )
    artifact = artifact_checker._evaluate_artifact_row()
    artifact_verified = bool(artifact_checker._failed_gate(artifact) is None)
    field_error = float(
        2.0
        * source.total_interaction_embedding
        * CHAPTER6_SLICE_WORKING_ENERGY_RADIUS
    )
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        high_root,
        field_error_bound=field_error,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    high_enclosed = bool(
        neighborhood.reference_transfer_enclosed
        and 0.0 < neighborhood.contraction_ratio < 1.0
    )
    return _build_row(
        low_tensor_root_max_abs_residual=low_root.result.max_abs_residual,
        source_energy_residual_bound=source.energy_residual_bound,
        center_low_response_bound=quadratic.frobenius_norm_upper_bound,
        center_cubic_frobenius_upper=cubic.frobenius_norm_upper_bound,
        uniform_fourth_frobenius_upper=(
            artifact.maximum_total_frobenius_upper
        ),
        certified_p2468_energy_radius=(
            artifact_checker.CHAPTER6_DEPTH5_ENERGY_RADIUS
        ),
        neighborhood_field_error_bound=field_error,
        high_response_bound=neighborhood.contraction_ratio,
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        source_sobolev_gate_closed=source_closed,
        exact_quadratic_frame_certified=(
            quadratic_frame.exact_frame_certified
        ),
        every_quadratic_directional_jet_enclosed=every_quadratic_jet,
        source_quadratic_tensor_enclosed=quadratic.closed,
        exact_cubic_frame_certified=frame.exact_frame_certified,
        every_directional_jet_enclosed=every_jet,
        source_cubic_tensor_enclosed=cubic.closed,
        depth5_artifact_verified=artifact_verified,
        small_ball_high_response_enclosed=high_enclosed,
    )


def _failed_gate(
    row: Chapter6WLCP2468SliceResponseRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter6WLCP2468SliceResponseRow):
        return "row_type"
    finite = np.asarray(
        [
            row.low_tensor_root_max_abs_residual,
            row.source_energy_residual_bound,
            row.center_low_response_bound,
            row.center_cubic_frobenius_upper,
            row.uniform_fourth_frobenius_upper,
            row.working_energy_radius,
            row.certified_p2468_energy_radius,
            row.neighborhood_field_error_bound,
            row.high_response_bound,
            row.uniform_p2468_low_response_bound,
            row.maximum_permitted_low_response_bound,
            row.cross_response_bound,
            row.schur_energy_correction_bound,
            row.correction_radius_margin,
            row.elapsed_seconds,
        ],
        dtype=float,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.source_maximum_degree
        == CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE
        and row.source_residual_maximum_degree
        == CHAPTER6_SLICE_SOURCE_MAXIMUM_DEGREE
        and row.low_tensor_maximum_degree == 60
        and row.precision_bits == CHAPTER6_SLICE_PRECISION_BITS
        and row.quadratic_direction_count == 10
        and row.direction_count == 20
        and bool(np.all(np.isfinite(finite)))
        and bool(np.all(finite[:-1] > 0.0))
        and row.elapsed_seconds >= 0.0
        and row.working_energy_radius
        <= row.certified_p2468_energy_radius
    ):
        return "source"
    if not (
        row.source_sobolev_gate_closed
        and row.outward_scalar_arithmetic_certified
        and row.exact_quadratic_frame_certified
        and row.every_quadratic_directional_jet_enclosed
        and row.source_quadratic_tensor_enclosed
        and row.exact_cubic_frame_certified
        and row.every_directional_jet_enclosed
        and row.source_cubic_tensor_enclosed
        and row.depth5_artifact_verified
        and row.small_ball_high_response_enclosed
    ):
        return "components"
    try:
        theorem = evaluate_chapter6_wlc_p2468_slice_response_bound(
            center_low_response_bound=row.center_low_response_bound,
            center_cubic_frobenius_upper=(
                row.center_cubic_frobenius_upper
            ),
            uniform_fourth_frobenius_upper=(
                row.uniform_fourth_frobenius_upper
            ),
            working_energy_radius=row.working_energy_radius,
            certified_p2468_energy_radius=(
                row.certified_p2468_energy_radius
            ),
            high_response_bound=row.high_response_bound,
            high_residual_bound=row.source_energy_residual_bound,
        )
    except (TypeError, ValueError):
        return "theorem_inputs"
    identities = (
        (
            row.uniform_p2468_low_response_bound,
            theorem.uniform_p2468_low_response_bound,
        ),
        (
            row.maximum_permitted_low_response_bound,
            theorem.maximum_permitted_low_response_bound,
        ),
        (row.cross_response_bound, theorem.cross_response_bound),
        (
            row.schur_energy_correction_bound,
            theorem.schur_energy_correction_bound,
        ),
        (row.correction_radius_margin, theorem.correction_radius_margin),
    )
    if not all(_close(actual, expected) for actual, expected in identities):
        return "theorem_identity"
    if not (
        row.finite_angular_taylor_certified
        == theorem.finite_angular_taylor_certified
        and row.conditional_schur_budget_verified
        == theorem.conditional_schur_budget_verified
        and row.conditional_correction_subordinate
        == theorem.conditional_correction_subordinate
        and row.outward_scalar_arithmetic_certified
        == theorem.outward_scalar_arithmetic_certified
        and row.finite_angular_taylor_certified
        and row.conditional_schur_budget_verified
        and row.conditional_correction_subordinate
        and row.uniform_p2468_low_response_bound
        < row.maximum_permitted_low_response_bound
        and row.schur_energy_correction_bound < row.working_energy_radius
        and row.correction_radius_margin > 0.0
    ):
        return "slice_closure"
    if any(
        (
            row.finite_angular_transport_certified,
            row.slice_invariance_certified,
            row.uniform_l200_low_block,
            row.nonzero_high_base_transport,
            row.nonzero_p10_base,
            row.nonzero_p12_plus_base,
            row.continuum_source,
            row.continuum_coercivity,
            row.full_sphere,
        )
    ):
        return "claim_boundary"
    if not row.finite_angular_truncation_only:
        return "truncation_boundary"
    if row.status != "conditional_budget_only":
        return "status"
    return None


def _print_row(row: Chapter6WLCP2468SliceResponseRow) -> None:
    print(f"source_maximum_degree={row.source_maximum_degree}")
    print(
        "source_residual_maximum_degree="
        f"{row.source_residual_maximum_degree}"
    )
    print(f"low_tensor_maximum_degree={row.low_tensor_maximum_degree}")
    print(
        "low_tensor_root_max_abs_residual="
        f"{row.low_tensor_root_max_abs_residual:.15g}"
    )
    print(f"quadratic_direction_count={row.quadratic_direction_count}")
    print(f"direction_count={row.direction_count}")
    print(
        "source_energy_residual_bound="
        f"{row.source_energy_residual_bound:.15g}"
    )
    print(
        "center_low_response_bound="
        f"{row.center_low_response_bound:.15g}"
    )
    print(
        "center_cubic_frobenius_upper="
        f"{row.center_cubic_frobenius_upper:.15g}"
    )
    print(
        "uniform_fourth_frobenius_upper="
        f"{row.uniform_fourth_frobenius_upper:.15g}"
    )
    print(f"working_energy_radius={row.working_energy_radius:.15g}")
    print(f"high_response_bound={row.high_response_bound:.15g}")
    print(
        "uniform_p2468_low_response_bound="
        f"{row.uniform_p2468_low_response_bound:.15g}"
    )
    print(
        "maximum_permitted_low_response_bound="
        f"{row.maximum_permitted_low_response_bound:.15g}"
    )
    print(
        "schur_energy_correction_bound="
        f"{row.schur_energy_correction_bound:.15g}"
    )
    print(
        "correction_radius_margin="
        f"{row.correction_radius_margin:.15g}"
    )
    print(
        "finite_angular_taylor_certified="
        f"{int(row.finite_angular_taylor_certified)}"
    )
    print(
        "conditional_schur_budget_verified="
        f"{int(row.conditional_schur_budget_verified)}"
    )
    print(
        "conditional_correction_subordinate="
        f"{int(row.conditional_correction_subordinate)}"
    )
    print(
        "outward_scalar_arithmetic_certified="
        f"{int(row.outward_scalar_arithmetic_certified)}"
    )
    print(
        "finite_angular_truncation_only="
        f"{int(row.finite_angular_truncation_only)}"
    )
    print(
        "finite_angular_transport_certified="
        f"{int(row.finite_angular_transport_certified)}"
    )
    print(
        "nonzero_high_base_transport="
        f"{int(row.nonzero_high_base_transport)}"
    )
    print(f"nonzero_p10_base={int(row.nonzero_p10_base)}")
    print(f"nonzero_p12_plus_base={int(row.nonzero_p12_plus_base)}")
    print(f"continuum_source={int(row.continuum_source)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere={int(row.full_sphere)}")
    print(f"status={row.status}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP2468SliceResponseRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    _print_row(row)
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print(
        "check=passed: finite-angular Taylor certificate and "
        "conditional scalar budget verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

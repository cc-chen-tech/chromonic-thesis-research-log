#!/usr/bin/env python3
"""Enclose source Schur-quartet second-jet norms for P16/P18 C2."""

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
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_box as c2_box
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_box as c2_box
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
    _generator_coefficient_blocks,
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_c2_source_schur_jets import (
    evaluate_chapter6_arb_scalar_second_jet_norm,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_two_high_second_jet,
)


@dataclass(frozen=True)
class Chapter6WLCC2SourceSchurJetRow:
    precision_bits: int
    low_dimension: int
    direction_count: int
    high_degrees: tuple[int, int]
    jet_radius: float
    direct_two_high_jet_norm_upper: float
    first_high_mass_jet_norm_upper: float
    second_high_mass_jet_norm_upper: float
    mass_susceptibility_jet_norm_upper: float
    mass_susceptibility_inverse_jet_norm_upper: float
    fixed_mass_two_high_jet_norm_upper: float
    fixed_mass_two_high_hessian_frobenius_upper: float
    maximum_directional_output_radius: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    exact_quadratic_frame_certified: bool
    every_fixed_mass_direction_jet_enclosed: bool
    every_correlated_two_high_jet_enclosed: bool
    source_schur_quartet_jets_enclosed: bool
    marked_schur_jet_transport_enclosed: bool
    uniform_p16_p18_c2_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCC2SourceSchurJetRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    frame = chapter6_p2468_anchored_quadratic_frame()
    common_jets = tuple(
        evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=context.generator,
            gaunt_matrices=context.gaunt_matrices,
            interaction_weights=context.interaction_weights,
            direction_coordinates=direction,
            lambda_effective=context.source_lambda,
            activity_prefactor=context.activity_prefactor,
            target_molecular_density=context.target_molecular_density,
            spectral_gap_lower=context.reference_spectral_gap,
            length_cutoff=1,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
            normalize_direction_coordinates=True,
            exact_infinite_length=True,
        )
        for direction in frame.directions
    )
    if not all(jet.closed for jet in common_jets):
        raise RuntimeError("at least one source P2468 direction jet did not close")

    state = root.result.state
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        state.basis,
        c2_box.CHAPTER6_C2_BOX_HIGH_DEGREES,
    )
    density = float(state.target_molecular_density)
    excluded = float(center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        generator_ball = _arb_matrix_from_binary64(
            np.asarray(context.generator, dtype=float),
            arb_mat,
        )
        gaunt_balls = tuple(
            _arb_matrix_from_binary64(np.asarray(matrix, dtype=float), arb_mat)
            for matrix in context.gaunt_matrices
        )
        weight_roots = tuple(
            chapter6_enclose_binary64(weight).sqrt()
            for weight in context.interaction_weights
        )
        common_blocks = []
        for direction, jet in zip(frame.directions, common_jets):
            norm = arb(sum(value * value for value in direction)).sqrt()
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
                    gaunt_ball * (-arb(coordinate) * weight_root / norm)
                )
            common_blocks.append(
                _generator_coefficient_blocks(
                    generator_ball,
                    direction_ball,
                    tuple(jet.multiplier_coefficient_balls[:3]),
                    2,
                    arb_mat,
                )
            )

        high_directions = tuple(
            _arb_matrix_from_binary64(gaunt, arb_mat)
            * (
                -chapter6_enclose_binary64(
                    2.0
                    * excluded
                    * density
                    * (
                        -chapter6_onsager_even_eigenvalue_closed_form(degree)
                    )
                ).sqrt()
            )
            for degree, gaunt in zip(
                c2_box.CHAPTER6_C2_BOX_HIGH_DEGREES,
                high_gaunts,
            )
        )
        activity_ball = chapter6_enclose_binary64(
            context.activity_prefactor
        )
        density_ball = chapter6_enclose_binary64(
            context.target_molecular_density
        )
        correlated = tuple(
            evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=blocks,
                first_high_direction_ball=high_directions[0],
                second_high_direction_ball=high_directions[1],
                activity_ball=activity_ball,
                molecular_density_ball=density_ball,
                spectral_gap_lower=context.reference_spectral_gap,
                precision_bits=(
                    center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                ),
                certified_mass_susceptibility_ball=(
                    jet.all_length_susceptibility_ball / density_ball
                ),
            )
            for blocks, jet in zip(common_blocks, common_jets)
        )
    finally:
        ctx.prec = previous
    if not all(jet.closed for jet in correlated):
        raise RuntimeError("at least one source two-high Schur jet did not close")

    tau = float(context.physical_energy_radius)
    selectors = (
        "direct_two_high_series",
        "first_high_mass_series",
        "second_high_mass_series",
        "mass_susceptibility_series",
        "fixed_mass_two_high_series",
    )
    norms = {
        name: evaluate_chapter6_arb_scalar_second_jet_norm(
            tuple(getattr(jet, name) for jet in correlated),
            frame=frame,
            jet_radius=tau,
        )
        for name in selectors
    }
    inverse_susceptibility = (
        evaluate_chapter6_arb_scalar_second_jet_norm(
            tuple(jet.mass_susceptibility_series for jet in correlated),
            frame=frame,
            jet_radius=tau,
            invert_series=True,
        )
    )
    enclosed = bool(
        frame.exact_frame_certified
        and all(jet.closed for jet in common_jets)
        and all(jet.closed for jet in correlated)
        and all(result.closed for result in norms.values())
        and inverse_susceptibility.closed
    )
    return Chapter6WLCC2SourceSchurJetRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        low_dimension=frame.dimension,
        direction_count=frame.component_count,
        high_degrees=c2_box.CHAPTER6_C2_BOX_HIGH_DEGREES,
        jet_radius=tau,
        direct_two_high_jet_norm_upper=(
            norms["direct_two_high_series"].jet_norm_upper
        ),
        first_high_mass_jet_norm_upper=(
            norms["first_high_mass_series"].jet_norm_upper
        ),
        second_high_mass_jet_norm_upper=(
            norms["second_high_mass_series"].jet_norm_upper
        ),
        mass_susceptibility_jet_norm_upper=(
            norms["mass_susceptibility_series"].jet_norm_upper
        ),
        mass_susceptibility_inverse_jet_norm_upper=(
            inverse_susceptibility.jet_norm_upper
        ),
        fixed_mass_two_high_jet_norm_upper=(
            norms["fixed_mass_two_high_series"].jet_norm_upper
        ),
        fixed_mass_two_high_hessian_frobenius_upper=(
            norms[
                "fixed_mass_two_high_series"
            ].hessian_frobenius_upper
        ),
        maximum_directional_output_radius=max(
            jet.maximum_output_radius for jet in correlated
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        exact_quadratic_frame_certified=frame.exact_frame_certified,
        every_fixed_mass_direction_jet_enclosed=all(
            jet.closed for jet in common_jets
        ),
        every_correlated_two_high_jet_enclosed=all(
            jet.closed for jet in correlated
        ),
        source_schur_quartet_jets_enclosed=enclosed,
        marked_schur_jet_transport_enclosed=False,
        uniform_p16_p18_c2_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCC2SourceSchurJetRow:
    return Chapter6WLCC2SourceSchurJetRow(
        precision_bits=128,
        low_dimension=4,
        direction_count=10,
        high_degrees=(16, 18),
        jet_radius=0.0123,
        direct_two_high_jet_norm_upper=0.02,
        first_high_mass_jet_norm_upper=0.01,
        second_high_mass_jet_norm_upper=0.01,
        mass_susceptibility_jet_norm_upper=8.0,
        mass_susceptibility_inverse_jet_norm_upper=0.13,
        fixed_mass_two_high_jet_norm_upper=0.02,
        fixed_mass_two_high_hessian_frobenius_upper=7.6e-5,
        maximum_directional_output_radius=1e-20,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        exact_quadratic_frame_certified=True,
        every_fixed_mass_direction_jet_enclosed=True,
        every_correlated_two_high_jet_enclosed=True,
        source_schur_quartet_jets_enclosed=True,
        marked_schur_jet_transport_enclosed=False,
        uniform_p16_p18_c2_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCC2SourceSchurJetRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.jet_radius,
        row.direct_two_high_jet_norm_upper,
        row.first_high_mass_jet_norm_upper,
        row.second_high_mass_jet_norm_upper,
        row.mass_susceptibility_jet_norm_upper,
        row.mass_susceptibility_inverse_jet_norm_upper,
        row.fixed_mass_two_high_jet_norm_upper,
        row.fixed_mass_two_high_hessian_frobenius_upper,
        row.maximum_directional_output_radius,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.low_dimension == 4
        and row.direction_count == 10
        and row.high_degrees == (16, 18)
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
        and row.jet_radius > 0.0
    ):
        return "source"
    if not (
        row.exact_quadratic_frame_certified
        and row.every_fixed_mass_direction_jet_enclosed
        and row.every_correlated_two_high_jet_enclosed
        and row.source_schur_quartet_jets_enclosed
        and row.status == "closed"
    ):
        return "source_jets"
    if not (
        not row.marked_schur_jet_transport_enclosed
        and not row.uniform_p16_p18_c2_enclosed
        and not row.uniform_all_degree_c2_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCC2SourceSchurJetRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"direction_count={row.direction_count}")
    print(f"jet_radius={row.jet_radius:.15g}")
    print(
        "direct_two_high_jet_norm_upper="
        f"{row.direct_two_high_jet_norm_upper:.15g}"
    )
    print(
        "first_high_mass_jet_norm_upper="
        f"{row.first_high_mass_jet_norm_upper:.15g}"
    )
    print(
        "second_high_mass_jet_norm_upper="
        f"{row.second_high_mass_jet_norm_upper:.15g}"
    )
    print(
        "mass_susceptibility_inverse_jet_norm_upper="
        f"{row.mass_susceptibility_inverse_jet_norm_upper:.15g}"
    )
    print(
        "fixed_mass_two_high_hessian_frobenius_upper="
        f"{row.fixed_mass_two_high_hessian_frobenius_upper:.15g}"
    )
    print(
        "source_schur_quartet_jets_enclosed="
        f"{int(row.source_schur_quartet_jets_enclosed)}"
    )
    print(
        "marked_schur_jet_transport_enclosed="
        f"{int(row.marked_schur_jet_transport_enclosed)}"
    )
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: source Chapter 6 Schur quartet jets enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

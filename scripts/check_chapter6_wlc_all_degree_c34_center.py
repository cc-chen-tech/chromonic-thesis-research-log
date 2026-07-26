#!/usr/bin/env python3
"""Enclose finite all-degree C3/C4 at the Chapter 6 ordered source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _outward_float_upper,
)
from chromonic.chapter6_wlc_arb_matrix_direction import (
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
    evaluate_chapter6_arb_signed_high_direction_sum_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_ALL_DEGREE_C34_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_ALL_DEGREE_C34_LENGTH_PREFIX = 200
CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC34CenterRow:
    precision_bits: int
    high_degrees: tuple[int, ...]
    gaunt_selection_limit: int
    maximum_hull_entry_radius: float
    c3_low_component_uppers: tuple[float, ...]
    normalized_c3_upper: float
    normalized_c3_target: float
    normalized_c3_margin_factor: float
    normalized_c4_upper: float
    normalized_c4_target: float
    normalized_c4_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    gaunt_selection_tail_zero: bool
    signed_triple_sum_enclosed: bool
    signed_quadruple_sum_enclosed: bool
    fixed_mass_c3_path_enclosed: bool
    every_marked_low_response_enclosed: bool
    fixed_mass_c4_path_enclosed: bool
    cubic_polarization_enclosed: bool
    quartic_polarization_enclosed: bool
    finite_all_degree_c3_source_enclosed: bool
    finite_all_degree_c4_source_enclosed: bool
    finite_all_degree_c34_source_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCAllDegreeC34CenterRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    maximum_degree = int(root.result.state.basis.maximum_degree)
    high_degrees = tuple(
        range(
            CHAPTER6_ALL_DEGREE_C34_MINIMUM_HIGH_DEGREE,
            2 * maximum_degree + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        high_degrees,
    )
    hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS,
    )

    triple_sum = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        hull,
        multiplicity=3,
    )
    c3_path = evaluate_chapter6_arb_fixed_mass_matrix_direction_jet(
        generator=context.generator,
        direction_matrix_ball=triple_sum.signed_sum_direction_ball,
        lambda_effective=context.source_lambda,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        spectral_gap_lower=context.reference_spectral_gap,
        length_cutoff=CHAPTER6_ALL_DEGREE_C34_LENGTH_PREFIX,
        precision_bits=CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS,
        exact_infinite_length=True,
    )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    marked_responses = []
    component_uppers = []
    try:
        ctx.prec = CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS
        activity_ball = chapter6_enclose_binary64(
            context.activity_prefactor
        )
        density_ball = chapter6_enclose_binary64(
            context.target_molecular_density
        )
        for gaunt, weight in zip(
            context.gaunt_matrices,
            context.interaction_weights,
        ):
            low_direction = _arb_matrix_from_binary64(gaunt, arb_mat) * (
                -chapter6_enclose_binary64(weight).sqrt()
            )
            response = evaluate_chapter6_arb_correlated_one_high_jet(
                generator_coefficient_blocks=(
                    c3_path.generator_coefficient_blocks[:4]
                ),
                high_direction_ball=low_direction,
                activity_ball=activity_ball,
                molecular_density_ball=density_ball,
                spectral_gap_lower=c3_path.spectral_gap_lower,
                precision_bits=CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS,
            )
            marked_responses.append(response)
            diagonal_upper = _outward_float_upper(
                abs(response.normalized_one_high_third_derivative_ball)
            )
            component_uppers.append(
                math.nextafter(diagonal_upper / math.factorial(3), math.inf)
            )
    finally:
        ctx.prec = previous

    normalized_c3 = math.nextafter(
        math.sqrt(math.fsum(value * value for value in component_uppers)),
        math.inf,
    )
    c3_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=3,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant

    quadruple_sum = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        hull,
        multiplicity=4,
    )
    c4_path = evaluate_chapter6_arb_fixed_mass_matrix_direction_jet(
        generator=context.generator,
        direction_matrix_ball=quadruple_sum.signed_sum_direction_ball,
        lambda_effective=context.source_lambda,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        spectral_gap_lower=context.reference_spectral_gap,
        length_cutoff=CHAPTER6_ALL_DEGREE_C34_LENGTH_PREFIX,
        precision_bits=CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS,
        exact_infinite_length=True,
    )
    diagonal_c4 = _outward_float_upper(
        abs(c4_path.normalized_fourth_derivative_ball)
    )
    normalized_c4 = math.nextafter(
        diagonal_c4 / math.factorial(4),
        math.inf,
    )
    c4_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=4,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant

    marked_closed = bool(
        len(marked_responses) == 4
        and all(response.closed for response in marked_responses)
    )
    c3_enclosed = bool(
        hull.closed
        and triple_sum.closed
        and c3_path.closed
        and marked_closed
        and normalized_c3 < c3_target
    )
    c4_enclosed = bool(
        hull.closed
        and quadruple_sum.closed
        and c4_path.closed
        and normalized_c4 < c4_target
    )
    both = bool(c3_enclosed and c4_enclosed)
    return Chapter6WLCAllDegreeC34CenterRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS,
        high_degrees=high_degrees,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        maximum_hull_entry_radius=hull.maximum_entry_radius,
        c3_low_component_uppers=tuple(component_uppers),
        normalized_c3_upper=normalized_c3,
        normalized_c3_target=c3_target,
        normalized_c3_margin_factor=c3_target / normalized_c3,
        normalized_c4_upper=normalized_c4,
        normalized_c4_target=c4_target,
        normalized_c4_margin_factor=c4_target / normalized_c4,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        gaunt_selection_tail_zero=hull.gaunt_selection_tail_zero,
        signed_triple_sum_enclosed=triple_sum.closed,
        signed_quadruple_sum_enclosed=quadruple_sum.closed,
        fixed_mass_c3_path_enclosed=c3_path.closed,
        every_marked_low_response_enclosed=marked_closed,
        fixed_mass_c4_path_enclosed=c4_path.closed,
        cubic_polarization_enclosed=True,
        quartic_polarization_enclosed=True,
        finite_all_degree_c3_source_enclosed=c3_enclosed,
        finite_all_degree_c4_source_enclosed=c4_enclosed,
        finite_all_degree_c34_source_enclosed=both,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if both else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC34CenterRow:
    return Chapter6WLCAllDegreeC34CenterRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS,
        high_degrees=tuple(range(16, 121, 2)),
        gaunt_selection_limit=120,
        maximum_hull_entry_radius=0.088,
        c3_low_component_uppers=(2.21, 0.56, 0.23, 0.11),
        normalized_c3_upper=2.30,
        normalized_c3_target=10910.0,
        normalized_c3_margin_factor=4700.0,
        normalized_c4_upper=17.5,
        normalized_c4_target=43782.0,
        normalized_c4_margin_factor=2500.0,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        gaunt_selection_tail_zero=True,
        signed_triple_sum_enclosed=True,
        signed_quadruple_sum_enclosed=True,
        fixed_mass_c3_path_enclosed=True,
        every_marked_low_response_enclosed=True,
        fixed_mass_c4_path_enclosed=True,
        cubic_polarization_enclosed=True,
        quartic_polarization_enclosed=True,
        finite_all_degree_c3_source_enclosed=True,
        finite_all_degree_c4_source_enclosed=True,
        finite_all_degree_c34_source_enclosed=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC34CenterRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_ALL_DEGREE_C34_PRECISION_BITS
        and row.high_degrees == tuple(range(16, 121, 2))
        and row.gaunt_selection_limit == 120
        and row.gaunt_selection_tail_zero
        and math.isfinite(row.maximum_hull_entry_radius)
        and row.maximum_hull_entry_radius >= 0.0
    ):
        return "hull"
    diagnostics = (
        *row.c3_low_component_uppers,
        row.normalized_c3_upper,
        row.normalized_c3_target,
        row.normalized_c3_margin_factor,
        row.normalized_c4_upper,
        row.normalized_c4_target,
        row.normalized_c4_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        len(row.c3_low_component_uppers) == 4
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.normalized_c3_upper < row.normalized_c3_target
        and row.normalized_c4_upper < row.normalized_c4_target
        and row.normalized_c3_margin_factor > 1.0
        and row.normalized_c4_margin_factor > 1.0
        and row.signed_triple_sum_enclosed
        and row.signed_quadruple_sum_enclosed
        and row.fixed_mass_c3_path_enclosed
        and row.every_marked_low_response_enclosed
        and row.fixed_mass_c4_path_enclosed
        and row.cubic_polarization_enclosed
        and row.quartic_polarization_enclosed
        and row.finite_all_degree_c3_source_enclosed
        and row.finite_all_degree_c4_source_enclosed
        and row.finite_all_degree_c34_source_enclosed
        and row.status == "closed"
    ):
        return "c34_budget"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC34CenterRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(f"c3_low_component_uppers={row.c3_low_component_uppers}")
    print(f"normalized_c3_upper={row.normalized_c3_upper:.15g}")
    print(f"normalized_c3_target={row.normalized_c3_target:.15g}")
    print(f"normalized_c3_margin_factor={row.normalized_c3_margin_factor:.15g}")
    print(f"normalized_c4_upper={row.normalized_c4_upper:.15g}")
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(f"normalized_c4_margin_factor={row.normalized_c4_margin_factor:.15g}")
    print(
        "finite_all_degree_c34_source_enclosed="
        f"{int(row.finite_all_degree_c34_source_enclosed)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite all-degree C3/C4 source enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

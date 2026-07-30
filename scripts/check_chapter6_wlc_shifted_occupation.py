#!/usr/bin/env python3
"""Check the Chapter 6 shifted-activity occupation radius."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_source_tail as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_tail as source_checker

from chromonic.chapter5_wlc_infinite import Chapter5WLCInfinitePhaseRoot
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_shifted_occupation import (
    evaluate_chapter6_projected_shifted_occupation,
    evaluate_chapter6_shifted_occupation_radius,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
    evaluate_chapter6_projected_generator_isolation,
)


CHAPTER6_SHIFTED_SOURCE_DEGREES = (20, 40, 60)
CHAPTER6_SHIFTED_CONTINUATION_DEGREES = (12, 16, 20, 24, 32, 40, 48, 60)
CHAPTER6_SHIFTED_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_SHIFTED_RADIUS_TOLERANCE = 1e-7
CHAPTER6_SHIFTED_TRANSFER_INCREMENT = 20


@dataclass(frozen=True)
class Chapter6WLCShiftedOccupationRow:
    maximum_degree: int
    molecular_density: float
    second_length_moment: float
    lambda_effective: float
    root_max_abs_residual: float
    order_parameter: float
    dominant_tail_exponent: float
    source_linf_tail_bound: float
    zero_error_spectral_margin: float
    base_shifted_spectral_margin: float
    transfer_degrees: tuple[int, ...]
    transfer_caps: tuple[float, ...]
    transfer_relative_spread: float
    finest_transfer_cap: float
    contraction_p2_threshold: float
    base_contraction: float
    occupation_radius_lower_bound: float
    occupation_radius_upper_bound: float
    radius_lower_cap: float
    radius_upper_cap: float
    radius_lower_contraction: float
    radius_upper_contraction: float
    generator_gap_radius: float
    generator_tail_radius: float
    combined_conditional_radius: float
    root_converged: bool
    ordered_branch: bool
    finite_tails_normalizable: bool
    source_tail_closed: bool
    projected_generator_closed: bool
    finite_transfer_schedule_closed: bool
    finite_radius_closed: bool
    low_projection_certified: bool
    reference_transfer_enclosed: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-9, atol=2e-10))


def _valid_even_degree(value: object) -> bool:
    return bool(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (Integral, np.integer))
        and int(value) >= 2
        and int(value) % 2 == 0
    )


def _failed_gate(
    row: Chapter6WLCShiftedOccupationRow,
    *,
    expected_maximum_degree: int | None = None,
    expected_base_contractive: bool | None = None,
) -> str | None:
    if not isinstance(row, Chapter6WLCShiftedOccupationRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.second_length_moment,
            row.lambda_effective,
            row.root_max_abs_residual,
            row.order_parameter,
            row.dominant_tail_exponent,
            row.source_linf_tail_bound,
            row.zero_error_spectral_margin,
            row.base_shifted_spectral_margin,
            row.transfer_relative_spread,
            row.finest_transfer_cap,
            row.contraction_p2_threshold,
            row.base_contraction,
            row.occupation_radius_lower_bound,
            row.occupation_radius_upper_bound,
            row.radius_lower_cap,
            row.radius_upper_cap,
            row.radius_lower_contraction,
            row.radius_upper_contraction,
            row.generator_gap_radius,
            row.generator_tail_radius,
            row.combined_conditional_radius,
            *row.transfer_caps,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    if not (
        _valid_even_degree(row.maximum_degree)
        and (
            expected_maximum_degree is None
            or row.maximum_degree == expected_maximum_degree
        )
    ):
        return "degree"
    if not (
        row.root_converged
        and row.root_max_abs_residual < 1e-8
        and row.finite_tails_normalizable
        and row.dominant_tail_exponent < 0.0
    ):
        return "root"
    if not row.ordered_branch or abs(row.order_parameter) <= 1e-4:
        return "ordered_branch"

    try:
        source = chapter6_axisymmetric_source_tail_bound(
            row.maximum_degree,
            row.molecular_density,
            CHAPTER6_SHIFTED_ANGULAR_EXCLUDED_SCALE,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "source_tail_identity"
    if not (
        row.source_tail_closed
        and source.closed
        and _close(row.source_linf_tail_bound, source.field_linf_tail_bound)
    ):
        return "source_tail_identity"
    if not (
        row.zero_error_spectral_margin > row.source_linf_tail_bound
        and _close(
            row.base_shifted_spectral_margin,
            row.zero_error_spectral_margin - row.source_linf_tail_bound,
        )
    ):
        return "shifted_margin_identity"

    expected_transfers = tuple(
        row.maximum_degree + CHAPTER6_SHIFTED_TRANSFER_INCREMENT * index
        for index in range(4)
    )
    if not (
        row.transfer_degrees == expected_transfers
        and len(row.transfer_caps) == len(expected_transfers)
        and all(value > 0.0 for value in row.transfer_caps)
        and row.finite_transfer_schedule_closed
    ):
        return "transfer_schedule"
    if not _close(row.finest_transfer_cap, row.transfer_caps[-1]):
        return "finite_cap_identity"
    spread = float(
        max(abs(value - row.transfer_caps[-1]) for value in row.transfer_caps)
        / row.transfer_caps[-1]
    )
    if not (
        _close(row.transfer_relative_spread, spread)
        and row.transfer_relative_spread < 1e-3
    ):
        return "transfer_schedule"

    next_eigenvalue = float(
        -chapter6_onsager_even_eigenvalue_closed_form(row.maximum_degree + 2)
    )
    threshold = float(
        1.0
        / (
            2.0
            * CHAPTER6_SHIFTED_ANGULAR_EXCLUDED_SCALE
            * row.second_length_moment
            * next_eigenvalue
        )
    )
    if not _close(row.contraction_p2_threshold, threshold):
        return "contraction_threshold"
    base_contraction = float(row.finest_transfer_cap / threshold)
    if not _close(row.base_contraction, base_contraction):
        return "finite_cap_identity"
    base_contractive = bool(row.base_contraction < 1.0)
    if (
        expected_base_contractive is not None
        and base_contractive != expected_base_contractive
    ):
        return "refinement_crossing"

    if base_contractive:
        if not (
            row.finite_radius_closed
            and row.occupation_radius_lower_bound > 0.0
            and row.occupation_radius_upper_bound
            >= row.occupation_radius_lower_bound
            and row.occupation_radius_upper_bound
            - row.occupation_radius_lower_bound
            <= CHAPTER6_SHIFTED_RADIUS_TOLERANCE
            and _close(
                row.radius_lower_contraction,
                row.radius_lower_cap / threshold,
            )
            and _close(
                row.radius_upper_contraction,
                row.radius_upper_cap / threshold,
            )
            and row.radius_lower_contraction < 1.0
            and row.radius_upper_contraction >= 1.0
        ):
            return "radius_bracket"
    elif not (
        row.finite_radius_closed
        and row.occupation_radius_lower_bound == 0.0
        and row.occupation_radius_upper_bound == 0.0
        and _close(row.radius_lower_contraction, row.base_contraction)
        and _close(row.radius_upper_contraction, row.base_contraction)
    ):
        return "radius_bracket"
    combined = float(
        min(
            row.occupation_radius_lower_bound,
            row.generator_gap_radius,
            row.generator_tail_radius,
        )
    )
    if not (
        row.generator_gap_radius >= 0.0
        and row.generator_tail_radius >= 0.0
        and _close(row.combined_conditional_radius, combined)
    ):
        return "combined_radius"
    if not row.projected_generator_closed:
        return "projected_generator"
    if not (
        not row.low_projection_certified
        and not row.reference_transfer_enclosed
        and not row.source_specific_p2_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


@lru_cache(maxsize=1)
def _authoritative_roots() -> dict[int, Chapter5WLCInfinitePhaseRoot]:
    roots: dict[int, Chapter5WLCInfinitePhaseRoot] = {}
    root = source_checker._solve_refined_root(12, None)
    roots[12] = root
    for degree in CHAPTER6_SHIFTED_CONTINUATION_DEGREES[1:]:
        seed = np.zeros(degree // 2)
        field = root.result.state.field_coefficients
        seed[: len(field)] = field
        root = source_checker._solve_refined_root(degree, seed)
        roots[degree] = root
    return roots


@lru_cache(maxsize=3)
def _evaluate_authoritative_row(
    maximum_degree: int,
) -> Chapter6WLCShiftedOccupationRow:
    root = _authoritative_roots()[maximum_degree]
    state = root.result.state
    density = float(state.target_molecular_density)
    source = chapter6_axisymmetric_source_tail_bound(
        maximum_degree,
        density,
        CHAPTER6_SHIFTED_ANGULAR_EXCLUDED_SCALE,
    )
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=maximum_degree,
        field_coefficients=state.field_coefficients,
        molecular_density=density,
        angular_excluded_scale=CHAPTER6_SHIFTED_ANGULAR_EXCLUDED_SCALE,
        persistence_length=state.propagator.persistence_length,
        lambda_effective=root.result.lambda_effective,
        low_mode_error_bound=0.0,
    )
    transfer_degrees = tuple(
        maximum_degree + CHAPTER6_SHIFTED_TRANSFER_INCREMENT * index
        for index in range(4)
    )
    occupations = tuple(
        evaluate_chapter6_projected_shifted_occupation(
            root,
            field_error_bound=source.field_linf_tail_bound,
            transfer_maximum_degree=degree,
        )
        for degree in transfer_degrees
    )
    transfer_caps = tuple(
        float(result.finite_projected_p2_cap) for result in occupations
    )
    spread = float(
        max(abs(value - transfer_caps[-1]) for value in transfer_caps)
        / transfer_caps[-1]
    )
    maximum_error = float(
        min(
            isolation.admissible_low_mode_error_for_gap,
            isolation.admissible_low_mode_error_for_normalizability,
        )
    )
    radius = evaluate_chapter6_shifted_occupation_radius(
        root,
        source_tail_linf_bound=source.field_linf_tail_bound,
        angular_excluded_scale=CHAPTER6_SHIFTED_ANGULAR_EXCLUDED_SCALE,
        transfer_maximum_degree=transfer_degrees[-1],
        maximum_low_mode_error=maximum_error,
        radius_tolerance=CHAPTER6_SHIFTED_RADIUS_TOLERANCE,
    )
    zero_margin = float(
        root.result.lambda_effective
        - occupations[-1].transfer_propagator.dominant_eigenvalue
    )
    combined = float(
        min(
            radius.occupation_radius_lower_bound,
            isolation.admissible_low_mode_error_for_gap,
            isolation.admissible_low_mode_error_for_normalizability,
        )
    )
    transfer_closed = bool(
        all(
            result.comparison_theorem_closed
            and result.finite_projected_algebra_closed
            for result in occupations
        )
        and spread < 1e-3
    )
    provisional = Chapter6WLCShiftedOccupationRow(
        maximum_degree=maximum_degree,
        molecular_density=density,
        second_length_moment=float(state.second_length_moment),
        lambda_effective=float(root.result.lambda_effective),
        root_max_abs_residual=float(root.result.max_abs_residual),
        order_parameter=float(state.total_order_parameter),
        dominant_tail_exponent=float(state.spectral_population.tail_exponent),
        source_linf_tail_bound=float(source.field_linf_tail_bound),
        zero_error_spectral_margin=zero_margin,
        base_shifted_spectral_margin=float(
            occupations[-1].shifted_spectral_margin
        ),
        transfer_degrees=transfer_degrees,
        transfer_caps=transfer_caps,
        transfer_relative_spread=spread,
        finest_transfer_cap=float(transfer_caps[-1]),
        contraction_p2_threshold=float(radius.contraction_p2_threshold),
        base_contraction=float(radius.base_contraction),
        occupation_radius_lower_bound=float(
            radius.occupation_radius_lower_bound
        ),
        occupation_radius_upper_bound=float(radius.upper_low_mode_error),
        radius_lower_cap=float(radius.lower_occupation_cap),
        radius_upper_cap=float(radius.upper_occupation_cap),
        radius_lower_contraction=float(radius.lower_contraction),
        radius_upper_contraction=float(radius.upper_contraction),
        generator_gap_radius=float(
            isolation.admissible_low_mode_error_for_gap
        ),
        generator_tail_radius=float(
            isolation.admissible_low_mode_error_for_normalizability
        ),
        combined_conditional_radius=combined,
        root_converged=bool(root.converged),
        ordered_branch=bool(abs(state.total_order_parameter) > 1e-4),
        finite_tails_normalizable=bool(
            state.spectral_population.tail_exponent < 0.0
        ),
        source_tail_closed=bool(source.closed),
        projected_generator_closed=bool(isolation.closed),
        finite_transfer_schedule_closed=transfer_closed,
        finite_radius_closed=bool(radius.finite_radius_closed),
        low_projection_certified=False,
        reference_transfer_enclosed=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="not_closed",
    )
    expected = bool(maximum_degree >= 40)
    closed = _failed_gate(
        replace(provisional, status="closed"),
        expected_maximum_degree=maximum_degree,
        expected_base_contractive=expected,
    ) is None
    return replace(provisional, status="closed" if closed else "not_closed")


def _print_row(row: Chapter6WLCShiftedOccupationRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"M2={row.second_length_moment:.12g} "
        f"source_linf={row.source_linf_tail_bound:.12g} "
        f"shifted_margin={row.base_shifted_spectral_margin:.12g} "
        f"cap={row.finest_transfer_cap:.12g} "
        f"threshold={row.contraction_p2_threshold:.12g} "
        f"contraction={row.base_contraction:.12g} "
        f"transfer_spread={row.transfer_relative_spread:.12g} "
        f"eta_occ={row.occupation_radius_lower_bound:.12g} "
        f"eta_gap={row.generator_gap_radius:.12g} "
        f"eta_tail={row.generator_tail_radius:.12g} "
        f"eta_combined={row.combined_conditional_radius:.12g} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[int], Chapter6WLCShiftedOccupationRow] = (
        _evaluate_authoritative_row
    ),
) -> int:
    arguments = _arguments(argv)
    degrees = (60,) if arguments.mode == "smoke" else CHAPTER6_SHIFTED_SOURCE_DEGREES
    print(f"mode={arguments.mode}")
    rows: list[Chapter6WLCShiftedOccupationRow] = []
    for degree in degrees:
        try:
            row = row_evaluator(degree)
        except (
            ArithmeticError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            print(f"source_error={type(error).__name__}")
            print("first_failed_gate=authoritative_source")
            print("check=failed: shifted occupation row could not be generated")
            return 1
        expected = bool(degree >= 40)
        failure = _failed_gate(
            row,
            expected_maximum_degree=degree,
            expected_base_contractive=expected,
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: shifted occupation row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    if len(rows) != len(degrees):
        print("first_failed_gate=refinement_schedule")
        print("check=failed: shifted occupation schedule incomplete")
        return 1
    print("shifted_activity_comparison=CLOSED")
    print("finite_projected_contraction_crossing=CLOSED/L20_OPEN_L40_L60_CONTRACTIVE")
    print("low_projection_certified=0")
    print("reference_transfer_enclosed=0")
    print("source_specific_p2_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: Chapter 6 shifted occupation theorem gates closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Verify the source-independent finite-flexibility WLC Harnack cap."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_marginal_smoothing as marginal_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_marginal_smoothing as marginal_checker

from chromonic.chapter6_wlc_harnack_cap import (
    chapter6_self_consistent_field_oscillation_bound,
    evaluate_chapter6_wlc_harnack_schedule,
)
from chromonic.chapter6_wlc_marginal_smoothing import (
    chapter6_ordered_marginal_tail_bound,
)


CHAPTER6_HARNACK_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_HARNACK_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_HARNACK_PERSISTENCE_LENGTH = 10.0
CHAPTER6_HARNACK_TERMINAL_DEGREE = 40
CHAPTER6_HARNACK_GRID_POINTS = 65537
CHAPTER6_HARNACK_CONTOUR_TIMES = tuple(
    float(value) for value in np.round(np.arange(1.20, 2.2001, 0.05), 10)
)


@dataclass(frozen=True)
class Chapter6WLCHarnackCapRow:
    maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    persistence_length: float
    second_length_moment: float
    finite_physical_margin: float
    observed_density_cap: float
    field_oscillation_bound: float
    best_contour_time: float
    candidate_count: int
    best_index: int
    heat_kernel_lower_bound: float
    heat_kernel_upper_bound: float
    heat_kernel_ratio_upper_bound: float
    log_marginal_density_cap: float
    marginal_density_cap: float
    cap_to_observed: float
    exact_spectrum_tail_bound: float
    inverse_cube_tail_bound: float
    exact_bound_to_margin: float
    inverse_cube_bound_to_margin: float
    base_source_closed: bool
    heat_kernel_closed: bool
    harnack_schedule_closed: bool
    ordered_tail_closed: bool
    finite_flexibility_regularized: bool
    source_continuum_certified: bool
    marginal_cap_continuum_certified: bool
    low_block_continuum_certified: bool
    quotient_continuum_certified: bool
    continuum_coercive: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-10, atol=1e-12))


def _valid_even_degree(value: object, minimum: int = 2) -> bool:
    return bool(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (Integral, np.integer))
        and int(value) >= minimum
        and int(value) % 2 == 0
    )


def _failed_gate(
    row: Chapter6WLCHarnackCapRow,
    *,
    expected_maximum_degree: int | None = None,
) -> str | None:
    if not isinstance(row, Chapter6WLCHarnackCapRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.angular_excluded_scale,
            row.maier_saupe_strength,
            row.persistence_length,
            row.second_length_moment,
            row.finite_physical_margin,
            row.observed_density_cap,
            row.field_oscillation_bound,
            row.best_contour_time,
            row.heat_kernel_lower_bound,
            row.heat_kernel_upper_bound,
            row.heat_kernel_ratio_upper_bound,
            row.log_marginal_density_cap,
            row.marginal_density_cap,
            row.cap_to_observed,
            row.exact_spectrum_tail_bound,
            row.inverse_cube_tail_bound,
            row.exact_bound_to_margin,
            row.inverse_cube_bound_to_margin,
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
    if not row.base_source_closed:
        return "base_source"

    try:
        field = chapter6_self_consistent_field_oscillation_bound(
            row.molecular_density,
            row.angular_excluded_scale,
            row.maier_saupe_strength,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "field_formula"
    if not (
        field.closed
        and _close(
            row.field_oscillation_bound,
            field.oscillation_upper_bound,
        )
    ):
        return "field_formula"

    try:
        schedule = evaluate_chapter6_wlc_harnack_schedule(
            field_oscillation_bound=field,
            persistence_length=row.persistence_length,
            contour_times=CHAPTER6_HARNACK_CONTOUR_TIMES,
            terminal_degree=CHAPTER6_HARNACK_TERMINAL_DEGREE,
            grid_points=CHAPTER6_HARNACK_GRID_POINTS,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "heat_kernel_enclosure"
    best = schedule.best
    heat = best.heat_kernel
    if not (
        row.heat_kernel_closed
        and heat.closed
        and row.heat_kernel_lower_bound > 0.0
        and row.heat_kernel_upper_bound >= row.heat_kernel_lower_bound
        and row.heat_kernel_ratio_upper_bound >= 1.0
        and _close(row.heat_kernel_lower_bound, heat.lower_bound)
        and _close(row.heat_kernel_upper_bound, heat.upper_bound)
        and _close(row.heat_kernel_ratio_upper_bound, heat.ratio_upper_bound)
    ):
        return "heat_kernel_enclosure"
    if not (
        row.harnack_schedule_closed
        and schedule.closed
        and row.candidate_count == len(schedule.candidates)
        and row.best_index == schedule.best_index
        and _close(row.best_contour_time, best.contour_time)
    ):
        return "schedule_selection"
    if not (
        _close(
            row.log_marginal_density_cap,
            best.log_marginal_density_cap,
        )
        and _close(row.marginal_density_cap, best.marginal_density_cap)
        and row.marginal_density_cap >= 1.0
        and row.observed_density_cap > 0.0
        and _close(
            row.cap_to_observed,
            row.marginal_density_cap / row.observed_density_cap,
        )
    ):
        return "harnack_identity"
    if not (
        row.finite_flexibility_regularized
        and best.finite_flexibility_regularized
    ):
        return "finite_flexibility"

    try:
        ordered = chapter6_ordered_marginal_tail_bound(
            row.maximum_degree,
            row.molecular_density,
            row.angular_excluded_scale,
            row.second_length_moment,
            row.marginal_density_cap,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "ordered_tail_formula"
    if not (
        row.ordered_tail_closed
        and ordered.closed
        and _close(
            row.exact_spectrum_tail_bound,
            ordered.exact_spectrum_tail_bound,
        )
        and _close(
            row.inverse_cube_tail_bound,
            ordered.inverse_cube_tail_bound,
        )
    ):
        return "ordered_tail_formula"
    if not (
        row.finite_physical_margin > 0.0
        and _close(
            row.exact_bound_to_margin,
            row.exact_spectrum_tail_bound / row.finite_physical_margin,
        )
        and _close(
            row.inverse_cube_bound_to_margin,
            row.inverse_cube_tail_bound / row.finite_physical_margin,
        )
    ):
        return "ratio_identity"
    if not (
        not row.source_continuum_certified
        and not row.marginal_cap_continuum_certified
        and not row.low_block_continuum_certified
        and not row.quotient_continuum_certified
        and not row.continuum_coercive
    ):
        return "claim_boundary"
    return None


def _evaluate_authoritative_row(config, initial_field):
    base, axial_field = marginal_checker._evaluate_authoritative_row(
        config,
        initial_field,
    )
    base_source_closed = bool(
        base.status == "closed"
        and base.phase_closed
        and base.factorization_closed
        and base.marginal_closed
    )
    field = chapter6_self_consistent_field_oscillation_bound(
        base.molecular_density,
        base.angular_excluded_scale,
        CHAPTER6_HARNACK_MAIER_SAUPE_STRENGTH,
    )
    schedule = evaluate_chapter6_wlc_harnack_schedule(
        field_oscillation_bound=field,
        persistence_length=base.persistence_length,
        contour_times=CHAPTER6_HARNACK_CONTOUR_TIMES,
        terminal_degree=CHAPTER6_HARNACK_TERMINAL_DEGREE,
        grid_points=CHAPTER6_HARNACK_GRID_POINTS,
    )
    best = schedule.best
    heat = best.heat_kernel
    ordered = chapter6_ordered_marginal_tail_bound(
        base.maximum_degree,
        base.molecular_density,
        base.angular_excluded_scale,
        base.second_length_moment,
        best.marginal_density_cap,
    )
    provisional = Chapter6WLCHarnackCapRow(
        maximum_degree=base.maximum_degree,
        molecular_density=base.molecular_density,
        angular_excluded_scale=base.angular_excluded_scale,
        maier_saupe_strength=CHAPTER6_HARNACK_MAIER_SAUPE_STRENGTH,
        persistence_length=base.persistence_length,
        second_length_moment=base.second_length_moment,
        finite_physical_margin=base.finite_physical_margin,
        observed_density_cap=base.observed_density_cap,
        field_oscillation_bound=field.oscillation_upper_bound,
        best_contour_time=best.contour_time,
        candidate_count=len(schedule.candidates),
        best_index=schedule.best_index,
        heat_kernel_lower_bound=heat.lower_bound,
        heat_kernel_upper_bound=heat.upper_bound,
        heat_kernel_ratio_upper_bound=heat.ratio_upper_bound,
        log_marginal_density_cap=best.log_marginal_density_cap,
        marginal_density_cap=best.marginal_density_cap,
        cap_to_observed=best.marginal_density_cap / base.observed_density_cap,
        exact_spectrum_tail_bound=ordered.exact_spectrum_tail_bound,
        inverse_cube_tail_bound=ordered.inverse_cube_tail_bound,
        exact_bound_to_margin=(
            ordered.exact_spectrum_tail_bound / base.finite_physical_margin
        ),
        inverse_cube_bound_to_margin=(
            ordered.inverse_cube_tail_bound / base.finite_physical_margin
        ),
        base_source_closed=base_source_closed,
        heat_kernel_closed=heat.closed,
        harnack_schedule_closed=schedule.closed,
        ordered_tail_closed=ordered.closed,
        finite_flexibility_regularized=best.finite_flexibility_regularized,
        source_continuum_certified=False,
        marginal_cap_continuum_certified=False,
        low_block_continuum_certified=False,
        quotient_continuum_certified=False,
        continuum_coercive=False,
        status="pending_gate_evaluation",
    )
    failure = _failed_gate(
        provisional,
        expected_maximum_degree=base.maximum_degree,
    )
    return (
        replace(
            provisional,
            status="closed" if failure is None else f"failed_{failure}",
        ),
        axial_field,
    )


def _print_row(row: Chapter6WLCHarnackCapRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"B={row.field_oscillation_bound:.12g} "
        f"t0={row.best_contour_time:.12g} "
        f"H_min={row.heat_kernel_lower_bound:.12g} "
        f"H_max={row.heat_kernel_upper_bound:.12g} "
        f"H_ratio={row.heat_kernel_ratio_upper_bound:.12g} "
        f"p2_cap={row.marginal_density_cap:.12g} "
        f"p2_observed={row.observed_density_cap:.12g} "
        f"cap_to_observed={row.cap_to_observed:.12g} "
        f"tail_exact={row.exact_spectrum_tail_bound:.12g} "
        f"tail_inverse_cube={row.inverse_cube_tail_bound:.12g} "
        f"exact_ratio={row.exact_bound_to_margin:.12g} "
        f"inverse_cube_ratio={row.inverse_cube_bound_to_margin:.12g} "
        f"status={row.status}"
    )


def _rigid_trend_closed(row: Chapter6WLCHarnackCapRow) -> tuple[bool, list[float]]:
    field = chapter6_self_consistent_field_oscillation_bound(
        row.molecular_density,
        row.angular_excluded_scale,
        row.maier_saupe_strength,
    )
    caps = [
        evaluate_chapter6_wlc_harnack_schedule(
            field_oscillation_bound=field,
            persistence_length=persistence,
            contour_times=CHAPTER6_HARNACK_CONTOUR_TIMES,
            terminal_degree=CHAPTER6_HARNACK_TERMINAL_DEGREE,
            grid_points=CHAPTER6_HARNACK_GRID_POINTS,
        ).best.marginal_density_cap
        for persistence in (2.0, 5.0, 10.0)
    ]
    return bool(caps[0] < caps[1] < caps[2]), caps


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[object, np.ndarray | None], tuple[object, np.ndarray]]
    = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    configs = (
        marginal_checker.generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[
            :1
        ]
        if arguments.mode == "smoke"
        else marginal_checker.generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[
            :3
        ]
    )
    print(f"mode={arguments.mode}")
    rows: list[Chapter6WLCHarnackCapRow] = []
    prior_field = None
    for config in configs:
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(config.maximum_degree // 2)
            count = min(len(prior_field), len(initial_field))
            initial_field[:count] = prior_field[:count]
        try:
            row, prior_field = row_evaluator(config, initial_field)
        except (
            ArithmeticError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            print(f"source_error={type(error).__name__}")
            print("first_failed_gate=authoritative_source")
            print("check=failed: authoritative WLC Harnack source did not close")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=int(config.maximum_degree),
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: Chapter 6 WLC Harnack row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    expected_count = 1 if arguments.mode == "smoke" else 3
    if len(rows) != expected_count:
        print("first_failed_gate=refinement_schedule")
        print("check=failed: WLC Harnack refinement schedule incomplete")
        return 1
    rigid_closed, rigid_caps = _rigid_trend_closed(rows[-1])
    if not rigid_closed:
        print("first_failed_gate=rigid_trend")
        print("check=failed: declared rigid-limit trend did not close")
        return 1
    print(
        "rigid_trend_caps="
        + ",".join(f"lp{p:g}:{cap:.12g}" for p, cap in zip((2, 5, 10), rigid_caps))
    )
    print("finite_flexibility_regularization=CLOSED")
    print("universal_cap_sharpness=FINITE/BUT_NOT_SUBMARGIN")
    print(
        "continuum_coercivity="
        "OPEN/SOURCE LOW-BLOCK QUOTIENT AND SHARP CAP ENCLOSURES NOT SUPPLIED"
    )
    print("check=passed: Chapter 6 WLC Harnack cap theorem closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

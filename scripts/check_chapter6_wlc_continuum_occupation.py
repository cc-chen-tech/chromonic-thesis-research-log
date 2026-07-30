#!/usr/bin/env python3
"""Certify the Chapter 6 continuum shifted-reference occupation cap."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_shifted_occupation as shifted_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_shifted_occupation as shifted_checker

from chromonic.chapter6_wlc_continuum_occupation import (
    _evaluate_continuum_occupation_from_components,
    evaluate_chapter6_barta_eigenvalue_bound,
    evaluate_chapter6_continuum_occupation_radius,
    evaluate_chapter6_heat_trace_bound,
)
from chromonic.chapter6_wlc_shifted_occupation import (
    evaluate_chapter6_projected_shifted_occupation,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
)
from chromonic.odf import onsager_legendre_eigenvalue


CHAPTER6_CONTINUUM_MAXIMUM_DEGREE = 60
CHAPTER6_CONTINUUM_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_CONTINUUM_TRIAL_PARAMETER = 4.5
CHAPTER6_CONTINUUM_BARTA_GRIDS = (5001, 10001, 20001)
CHAPTER6_CONTINUUM_SMOOTHING_TIMES = (0.4, 0.5, 0.6, 0.8)
CHAPTER6_CONTINUUM_PRODUCTION_SMOOTHING = 0.6
CHAPTER6_CONTINUUM_HEAT_TERMINAL_DEGREE = 80
CHAPTER6_CONTINUUM_DECIMAL_PRECISION = 50
CHAPTER6_CONTINUUM_MAXIMUM_LOW_ERROR = 0.12
CHAPTER6_CONTINUUM_RADIUS_TOLERANCE = 1e-7


@dataclass(frozen=True)
class Chapter6WLCContinuumOccupationRow:
    maximum_degree: int
    molecular_density: float
    second_length_moment: float
    lambda_effective: float
    root_max_abs_residual: float
    source_linf_tail_bound: float
    trial_parameter: float
    barta_grid_points: tuple[int, ...]
    barta_upper_bounds: tuple[float, ...]
    smoothing_times: tuple[float, ...]
    heat_trace_bounds: tuple[float, ...]
    smoothing_contractions: tuple[float, ...]
    shifted_spectral_margin: float
    potential_upper_exponent: float
    switch_time: float
    tail_start_length: int
    finite_length_contribution: float
    infinite_tail_contribution: float
    raw_occupation_cap: float
    p2_density_cap: float
    contraction_threshold: float
    contraction_ratio: float
    continuum_radius_lower_bound: float
    continuum_radius_upper_bound: float
    radius_lower_contraction: float
    radius_upper_contraction: float
    finite_shifted_p2_cap: float
    root_converged: bool
    barta_schedule_closed: bool
    heat_schedule_closed: bool
    exact_annealed_sum_closed: bool
    continuum_radius_closed: bool
    reference_transfer_enclosed: bool
    low_projection_certified: bool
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


def _failed_gate(row: Chapter6WLCContinuumOccupationRow) -> str | None:
    if not isinstance(row, Chapter6WLCContinuumOccupationRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.second_length_moment,
            row.lambda_effective,
            row.root_max_abs_residual,
            row.source_linf_tail_bound,
            row.trial_parameter,
            row.shifted_spectral_margin,
            row.potential_upper_exponent,
            row.switch_time,
            row.finite_length_contribution,
            row.infinite_tail_contribution,
            row.raw_occupation_cap,
            row.p2_density_cap,
            row.contraction_threshold,
            row.contraction_ratio,
            row.continuum_radius_lower_bound,
            row.continuum_radius_upper_bound,
            row.radius_lower_contraction,
            row.radius_upper_contraction,
            row.finite_shifted_p2_cap,
            *row.barta_upper_bounds,
            *row.heat_trace_bounds,
            *row.smoothing_contractions,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    if not (
        isinstance(row.maximum_degree, (Integral, np.integer))
        and not isinstance(row.maximum_degree, (bool, np.bool_))
        and row.maximum_degree == CHAPTER6_CONTINUUM_MAXIMUM_DEGREE
    ):
        return "degree"
    if not (
        row.root_converged
        and row.root_max_abs_residual >= 0.0
        and row.root_max_abs_residual < 1e-8
    ):
        return "root"
    if not (
        row.barta_schedule_closed
        and row.barta_grid_points == CHAPTER6_CONTINUUM_BARTA_GRIDS
        and len(row.barta_upper_bounds) == len(row.barta_grid_points)
        and np.all(np.asarray(row.barta_upper_bounds) > 0.0)
        and np.all(np.diff(row.barta_upper_bounds) < 0.0)
    ):
        return "barta_schedule"
    if not (
        row.heat_schedule_closed
        and row.smoothing_times == CHAPTER6_CONTINUUM_SMOOTHING_TIMES
        and len(row.heat_trace_bounds) == len(row.smoothing_times)
        and len(row.smoothing_contractions) == len(row.smoothing_times)
        and np.all(np.asarray(row.heat_trace_bounds) > 0.0)
        and np.all(np.diff(row.heat_trace_bounds) < 0.0)
        and np.all(np.asarray(row.smoothing_contractions) > 0.0)
    ):
        return "heat_schedule"
    if row.shifted_spectral_margin <= 0.0:
        return "spectral_decay"
    if not (
        row.switch_time > 0.0
        and row.tail_start_length == math.ceil(2.0 * row.switch_time)
    ):
        return "switch_identity"
    if not (
        row.exact_annealed_sum_closed
        and row.finite_length_contribution >= 0.0
        and row.infinite_tail_contribution > 0.0
        and _close(
            row.raw_occupation_cap,
            row.finite_length_contribution + row.infinite_tail_contribution,
        )
    ):
        return "annealed_sum_identity"
    if not (
        row.molecular_density > 0.0
        and _close(
            row.p2_density_cap,
            row.raw_occupation_cap / row.molecular_density,
        )
    ):
        return "cap_normalization"

    source = chapter6_axisymmetric_source_tail_bound(
        row.maximum_degree,
        row.molecular_density,
        CHAPTER6_CONTINUUM_ANGULAR_EXCLUDED_SCALE,
    )
    if not _close(
        row.source_linf_tail_bound,
        source.field_linf_tail_bound,
    ):
        return "source_tail_identity"
    expected_threshold = float(
        1.0
        / (
            2.0
            * CHAPTER6_CONTINUUM_ANGULAR_EXCLUDED_SCALE
            * row.second_length_moment
            * -onsager_legendre_eigenvalue(row.maximum_degree + 2)
        )
    )
    if not _close(row.contraction_threshold, expected_threshold):
        return "contraction_threshold"
    if not _close(
        row.contraction_ratio,
        row.p2_density_cap / row.contraction_threshold,
    ):
        return "contraction_identity"
    production_index = row.smoothing_times.index(
        CHAPTER6_CONTINUUM_PRODUCTION_SMOOTHING
    )
    if not (
        _close(
            row.contraction_ratio,
            row.smoothing_contractions[production_index],
        )
        and row.contraction_ratio < 0.5
    ):
        return "production"
    if not (
        row.continuum_radius_closed
        and row.continuum_radius_lower_bound > 0.0
        and row.continuum_radius_upper_bound
        >= row.continuum_radius_lower_bound
        and row.continuum_radius_upper_bound
        - row.continuum_radius_lower_bound
        <= CHAPTER6_CONTINUUM_RADIUS_TOLERANCE
        and row.radius_lower_contraction < 1.0
        and row.radius_upper_contraction >= 1.0
    ):
        return "radius"
    if not (
        row.finite_shifted_p2_cap > 0.0
        and row.finite_shifted_p2_cap < row.p2_density_cap
    ):
        return "finite_diagnostic"
    if not (
        row.reference_transfer_enclosed
        and not row.low_projection_certified
        and not row.source_specific_p2_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


@lru_cache(maxsize=1)
def _evaluate_authoritative_row() -> Chapter6WLCContinuumOccupationRow:
    root = shifted_checker._authoritative_roots()[
        CHAPTER6_CONTINUUM_MAXIMUM_DEGREE
    ]
    state = root.result.state
    density = float(state.target_molecular_density)
    source = chapter6_axisymmetric_source_tail_bound(
        CHAPTER6_CONTINUUM_MAXIMUM_DEGREE,
        density,
        CHAPTER6_CONTINUUM_ANGULAR_EXCLUDED_SCALE,
    )
    barta_bounds = tuple(
        evaluate_chapter6_barta_eigenvalue_bound(
            root,
            trial_parameter=CHAPTER6_CONTINUUM_TRIAL_PARAMETER,
            grid_points=points,
            decimal_precision=CHAPTER6_CONTINUUM_DECIMAL_PRECISION,
        )
        for points in CHAPTER6_CONTINUUM_BARTA_GRIDS
    )
    production_barta = barta_bounds[-1]
    heat_bounds = tuple(
        evaluate_chapter6_heat_trace_bound(
            persistence_length=state.propagator.persistence_length,
            smoothing_time=smoothing,
            terminal_degree=CHAPTER6_CONTINUUM_HEAT_TERMINAL_DEGREE,
            decimal_precision=CHAPTER6_CONTINUUM_DECIMAL_PRECISION,
        )
        for smoothing in CHAPTER6_CONTINUUM_SMOOTHING_TIMES
    )
    occupation_bounds = tuple(
        _evaluate_continuum_occupation_from_components(
            root,
            source.field_linf_tail_bound,
            CHAPTER6_CONTINUUM_ANGULAR_EXCLUDED_SCALE,
            production_barta,
            heat,
            CHAPTER6_CONTINUUM_DECIMAL_PRECISION,
        )
        for heat in heat_bounds
    )
    production_index = CHAPTER6_CONTINUUM_SMOOTHING_TIMES.index(
        CHAPTER6_CONTINUUM_PRODUCTION_SMOOTHING
    )
    production = occupation_bounds[production_index]
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=source.field_linf_tail_bound,
        angular_excluded_scale=CHAPTER6_CONTINUUM_ANGULAR_EXCLUDED_SCALE,
        maximum_low_mode_error=CHAPTER6_CONTINUUM_MAXIMUM_LOW_ERROR,
        radius_tolerance=CHAPTER6_CONTINUUM_RADIUS_TOLERANCE,
        trial_parameter=CHAPTER6_CONTINUUM_TRIAL_PARAMETER,
        barta_grid_points=CHAPTER6_CONTINUUM_BARTA_GRIDS[-1],
        smoothing_time=CHAPTER6_CONTINUUM_PRODUCTION_SMOOTHING,
        heat_terminal_degree=CHAPTER6_CONTINUUM_HEAT_TERMINAL_DEGREE,
        decimal_precision=CHAPTER6_CONTINUUM_DECIMAL_PRECISION,
    )
    finite = evaluate_chapter6_projected_shifted_occupation(
        root,
        field_error_bound=source.field_linf_tail_bound,
        transfer_maximum_degree=120,
    )
    provisional = Chapter6WLCContinuumOccupationRow(
        maximum_degree=CHAPTER6_CONTINUUM_MAXIMUM_DEGREE,
        molecular_density=density,
        second_length_moment=float(state.second_length_moment),
        lambda_effective=float(root.result.lambda_effective),
        root_max_abs_residual=float(root.result.max_abs_residual),
        source_linf_tail_bound=float(source.field_linf_tail_bound),
        trial_parameter=CHAPTER6_CONTINUUM_TRIAL_PARAMETER,
        barta_grid_points=CHAPTER6_CONTINUUM_BARTA_GRIDS,
        barta_upper_bounds=tuple(
            float(bound.eigenvalue_upper_bound) for bound in barta_bounds
        ),
        smoothing_times=CHAPTER6_CONTINUUM_SMOOTHING_TIMES,
        heat_trace_bounds=tuple(
            float(bound.trace_upper_bound) for bound in heat_bounds
        ),
        smoothing_contractions=tuple(
            float(bound.contraction_ratio) for bound in occupation_bounds
        ),
        shifted_spectral_margin=float(production.shifted_spectral_margin),
        potential_upper_exponent=float(
            production.potential_upper_exponent
        ),
        switch_time=float(production.switch_time),
        tail_start_length=int(production.tail_start_length),
        finite_length_contribution=float(
            production.finite_length_contribution
        ),
        infinite_tail_contribution=float(
            production.infinite_tail_contribution
        ),
        raw_occupation_cap=float(production.raw_occupation_cap),
        p2_density_cap=float(production.p2_density_cap),
        contraction_threshold=float(production.contraction_threshold),
        contraction_ratio=float(production.contraction_ratio),
        continuum_radius_lower_bound=float(radius.radius_lower_bound),
        continuum_radius_upper_bound=float(radius.radius_upper_bound),
        radius_lower_contraction=float(radius.lower_contraction),
        radius_upper_contraction=float(radius.upper_contraction),
        finite_shifted_p2_cap=float(finite.finite_projected_p2_cap),
        root_converged=bool(root.converged),
        barta_schedule_closed=bool(
            all(bound.closed for bound in barta_bounds)
        ),
        heat_schedule_closed=bool(
            all(bound.closed for bound in heat_bounds)
        ),
        exact_annealed_sum_closed=bool(production.closed),
        continuum_radius_closed=bool(radius.radius_closed),
        reference_transfer_enclosed=bool(
            production.reference_transfer_enclosed
        ),
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="not_closed",
    )
    closed = _failed_gate(replace(provisional, status="closed")) is None
    return replace(provisional, status="closed" if closed else "not_closed")


def _print_row(row: Chapter6WLCContinuumOccupationRow) -> None:
    print(
        f"row L={row.maximum_degree:d} "
        f"gamma_barta={row.barta_upper_bounds[-1]:.12g} "
        f"shifted_margin={row.shifted_spectral_margin:.12g} "
        f"heat={row.heat_trace_bounds[2]:.12g} "
        f"raw_cap={row.raw_occupation_cap:.12g} "
        f"p2_cap={row.p2_density_cap:.12g} "
        f"threshold={row.contraction_threshold:.12g} "
        f"contraction={row.contraction_ratio:.12g} "
        f"radius=[{row.continuum_radius_lower_bound:.12g},"
        f"{row.continuum_radius_upper_bound:.12g}] "
        f"finite_cap={row.finite_shifted_p2_cap:.12g} "
        f"status={row.status}"
    )
    print(
        "barta_schedule="
        + ",".join(f"{value:.12g}" for value in row.barta_upper_bounds)
    )
    print(
        "heat_schedule="
        + ",".join(f"{value:.12g}" for value in row.heat_trace_bounds)
    )
    print(
        "smoothing_contractions="
        + ",".join(f"{value:.12g}" for value in row.smoothing_contractions)
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[], Chapter6WLCContinuumOccupationRow] = (
        _evaluate_authoritative_row
    ),
) -> int:
    arguments = _arguments(argv)
    print(f"mode={arguments.mode}")
    try:
        row = row_evaluator()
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
        print("check=failed: continuum occupation row could not be generated")
        return 1
    failure = _failed_gate(row)
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: continuum occupation row did not close")
        return 1
    _print_row(row)
    print("barta_continuum_spectrum=CLOSED")
    print("heat_semigroup_smoothing=CLOSED")
    print("all_length_annealed_sum=CLOSED")
    print("reference_transfer_enclosed=1")
    print("low_projection_certified=0")
    print("source_specific_p2_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: Chapter 6 continuum occupation gates closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

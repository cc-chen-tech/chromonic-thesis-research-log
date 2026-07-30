#!/usr/bin/env python3
"""Check Chapter 6 stationary-source tails and conditional isolation."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseRoot,
    solve_chapter5_wlc_infinite_phase,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_harnack_cap import (
    chapter6_self_consistent_field_oscillation_bound,
    evaluate_chapter6_wlc_harnack_schedule,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
    evaluate_chapter6_projected_generator_isolation,
    evaluate_chapter6_wlc_source_lift_diagnostic,
)


CHAPTER6_SOURCE_TAIL_REFINEMENT = (12, 16, 20)
CHAPTER6_SOURCE_TAIL_BETA_STACKING_ENERGY = 0.3
CHAPTER6_SOURCE_TAIL_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_SOURCE_TAIL_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_SOURCE_TAIL_PERSISTENCE_LENGTH = 10.0
CHAPTER6_SOURCE_TAIL_TERMINAL_DEGREE = 40
CHAPTER6_SOURCE_TAIL_GRID_POINTS = 65537
CHAPTER6_SOURCE_TAIL_CONTOUR_TIMES = tuple(
    float(value) for value in np.round(np.arange(1.20, 2.2001, 0.05), 10)
)


@dataclass(frozen=True)
class Chapter6WLCSourceTailRow:
    maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    persistence_length: float
    lambda_effective: float
    second_length_moment: float
    field_coefficients: np.ndarray
    root_max_abs_residual: float
    order_parameter: float
    dominant_tail_exponent: float
    source_linf_tail_bound: float
    source_l2_tail_bound: float
    projected_isolation_gap: float
    ritz_residual_norm: float
    temple_eigenvalue_correction: float
    conditional_exact_gap_lower_bound: float
    conditional_tail_exponent_upper_bound: float
    admissible_low_mode_error_for_gap: float
    admissible_low_mode_error_for_normalizability: float
    jacobian_inverse_norm: float
    jacobian_condition_number: float
    lift_degrees: tuple[int, ...]
    lift_low_residual_norm: float
    lift_high_residual_norm: float
    lift_mass_residual: float
    lift_total_residual_norm: float
    newton_correction_indicator: float
    rigorous_tail_correction_indicator: float
    finite_polynomial_cap: float
    finite_marginal_minimum: float
    observed_high_sector_contraction: float
    universal_harnack_high_sector_contraction: float
    root_converged: bool
    ordered_branch: bool
    tails_normalizable: bool
    source_tail_closed: bool
    projected_generator_closed: bool
    lift_diagnostic_closed: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    newton_lipschitz_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-9, atol=2e-11))


def _valid_even_degree(value: object, minimum: int = 2) -> bool:
    return bool(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (Integral, np.integer))
        and int(value) >= minimum
        and int(value) % 2 == 0
    )


def _failed_gate(
    row: Chapter6WLCSourceTailRow,
    *,
    expected_maximum_degree: int | None = None,
) -> str | None:
    if not isinstance(row, Chapter6WLCSourceTailRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.angular_excluded_scale,
            row.maier_saupe_strength,
            row.persistence_length,
            row.lambda_effective,
            row.second_length_moment,
            row.root_max_abs_residual,
            row.order_parameter,
            row.dominant_tail_exponent,
            row.source_linf_tail_bound,
            row.source_l2_tail_bound,
            row.projected_isolation_gap,
            row.ritz_residual_norm,
            row.temple_eigenvalue_correction,
            row.conditional_exact_gap_lower_bound,
            row.conditional_tail_exponent_upper_bound,
            row.admissible_low_mode_error_for_gap,
            row.admissible_low_mode_error_for_normalizability,
            row.jacobian_inverse_norm,
            row.jacobian_condition_number,
            row.lift_low_residual_norm,
            row.lift_high_residual_norm,
            row.lift_mass_residual,
            row.lift_total_residual_norm,
            row.newton_correction_indicator,
            row.rigorous_tail_correction_indicator,
            row.finite_polynomial_cap,
            row.finite_marginal_minimum,
            row.observed_high_sector_contraction,
            row.universal_harnack_high_sector_contraction,
        ],
        dtype=float,
    )
    field = np.asarray(row.field_coefficients, dtype=float)
    if not bool(np.all(np.isfinite(finite))) or np.any(~np.isfinite(field)):
        return "row_finite"
    if not (
        _valid_even_degree(row.maximum_degree)
        and field.shape == (row.maximum_degree // 2,)
        and (
            expected_maximum_degree is None
            or row.maximum_degree == expected_maximum_degree
        )
    ):
        return "degree"
    if not (
        row.root_converged
        and row.root_max_abs_residual < 1e-8
        and row.tails_normalizable
        and row.dominant_tail_exponent < 0.0
    ):
        return "root"
    if not row.ordered_branch or abs(row.order_parameter) <= 1e-4:
        return "ordered_branch"

    try:
        source = chapter6_axisymmetric_source_tail_bound(
            row.maximum_degree,
            row.molecular_density,
            row.angular_excluded_scale,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "source_tail_identity"
    if not (
        row.source_tail_closed
        and source.closed
        and _close(row.source_linf_tail_bound, source.field_linf_tail_bound)
        and _close(row.source_l2_tail_bound, source.field_l2_tail_bound)
    ):
        return "source_tail_identity"

    try:
        isolation = evaluate_chapter6_projected_generator_isolation(
            maximum_degree=row.maximum_degree,
            field_coefficients=field,
            molecular_density=row.molecular_density,
            angular_excluded_scale=row.angular_excluded_scale,
            persistence_length=row.persistence_length,
            lambda_effective=row.lambda_effective,
            low_mode_error_bound=0.0,
        )
    except (ArithmeticError, TypeError, ValueError, np.linalg.LinAlgError):
        return "projected_generator"
    if not (
        row.projected_generator_closed
        and isolation.closed
        and _close(row.projected_isolation_gap, isolation.projected_isolation_gap)
        and _close(row.ritz_residual_norm, isolation.ritz_residual_norm)
    ):
        return "projected_generator"
    temple = row.ritz_residual_norm**2 / row.projected_isolation_gap
    if not (
        row.projected_isolation_gap > 0.0
        and row.ritz_residual_norm >= 0.0
        and _close(row.temple_eigenvalue_correction, temple)
        and _close(
            row.temple_eigenvalue_correction,
            isolation.temple_eigenvalue_correction,
        )
    ):
        return "temple_identity"
    if not (
        _close(
            row.conditional_exact_gap_lower_bound,
            isolation.conditional_exact_gap_lower_bound,
        )
        and _close(
            row.conditional_tail_exponent_upper_bound,
            isolation.conditional_tail_exponent_upper_bound,
        )
    ):
        return "conditional_gap"
    if not (
        row.admissible_low_mode_error_for_gap >= 0.0
        and row.admissible_low_mode_error_for_normalizability >= 0.0
        and _close(
            row.admissible_low_mode_error_for_gap,
            isolation.admissible_low_mode_error_for_gap,
        )
        and _close(
            row.admissible_low_mode_error_for_normalizability,
            isolation.admissible_low_mode_error_for_normalizability,
        )
    ):
        return "admissible_radii"

    if not (
        row.jacobian_inverse_norm > 0.0
        and row.jacobian_condition_number >= 1.0
    ):
        return "jacobian_inverse"
    expected_lifts = (
        row.maximum_degree + 4,
        row.maximum_degree + 8,
        row.maximum_degree + 16,
    )
    if row.lift_degrees != expected_lifts:
        return "refinement_degree"
    decomposition = math.sqrt(
        row.lift_low_residual_norm**2
        + row.lift_high_residual_norm**2
        + row.lift_mass_residual**2
    )
    if not (
        row.lift_diagnostic_closed
        and min(
            row.lift_low_residual_norm,
            row.lift_high_residual_norm,
            row.lift_mass_residual,
            row.lift_total_residual_norm,
        )
        >= 0.0
        and _close(row.lift_total_residual_norm, decomposition)
        and _close(
            row.newton_correction_indicator,
            row.jacobian_inverse_norm * row.lift_total_residual_norm,
        )
        and _close(
            row.rigorous_tail_correction_indicator,
            row.jacobian_inverse_norm * row.source_l2_tail_bound,
        )
    ):
        return "lift_residual_decomposition"
    if row.finite_polynomial_cap <= 0.0:
        return "finite_marginal_cap"

    next_eigenvalue = float(
        -chapter6_onsager_even_eigenvalue_closed_form(row.maximum_degree + 2)
    )
    observed = float(
        2.0
        * row.angular_excluded_scale
        * row.second_length_moment
        * row.finite_polynomial_cap
        * next_eigenvalue
    )
    try:
        field_bound = chapter6_self_consistent_field_oscillation_bound(
            row.molecular_density,
            row.angular_excluded_scale,
            row.maier_saupe_strength,
        )
        harnack = evaluate_chapter6_wlc_harnack_schedule(
            field_oscillation_bound=field_bound,
            persistence_length=row.persistence_length,
            contour_times=CHAPTER6_SOURCE_TAIL_CONTOUR_TIMES,
            terminal_degree=CHAPTER6_SOURCE_TAIL_TERMINAL_DEGREE,
            grid_points=CHAPTER6_SOURCE_TAIL_GRID_POINTS,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "high_contraction"
    universal = float(
        2.0
        * row.angular_excluded_scale
        * row.second_length_moment
        * harnack.best.marginal_density_cap
        * next_eigenvalue
    )
    if not (
        _close(row.observed_high_sector_contraction, observed)
        and _close(row.universal_harnack_high_sector_contraction, universal)
        and row.observed_high_sector_contraction < 1.0
        and row.universal_harnack_high_sector_contraction > 1.0
    ):
        return "high_contraction"
    if not (
        not row.low_projection_certified
        and not row.source_specific_p2_certified
        and not row.newton_lipschitz_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


@lru_cache(maxsize=1)
def _authoritative_degree_twelve_root() -> Chapter5WLCInfinitePhaseRoot:
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[-1]
    axisymmetric, _, _ = raw_checker._solve_authoritative_source(config)
    root = axisymmetric.result.nematic
    if not root.converged:
        raise RuntimeError("authoritative degree-twelve source did not converge")
    return root


def _solve_refined_root(
    maximum_degree: int,
    initial_field: np.ndarray | None,
) -> Chapter5WLCInfinitePhaseRoot:
    base = _authoritative_degree_twelve_root()
    if maximum_degree == 12:
        if initial_field is not None:
            raise ValueError("the first refinement source must not have a seed")
        return base
    basis = even_legendre_wlc_basis(
        maximum_degree,
        max(64, 4 * maximum_degree + 8),
    )
    if initial_field is None:
        raise ValueError("a refined source requires the previous field")
    seed = np.asarray(initial_field, dtype=float)
    if seed.shape != (maximum_degree // 2,):
        raise ValueError("the refined source seed has the wrong shape")
    return solve_chapter5_wlc_infinite_phase(
        basis=basis,
        molecular_density=base.result.state.target_molecular_density,
        initial_field_coefficients=seed,
        initial_lambda_effective=base.result.lambda_effective,
        beta=1.0,
        stacking_energy=CHAPTER6_SOURCE_TAIL_BETA_STACKING_ENERGY,
        excluded_volume_scale=CHAPTER6_SOURCE_TAIL_ANGULAR_EXCLUDED_SCALE,
        persistence_length=CHAPTER6_SOURCE_TAIL_PERSISTENCE_LENGTH,
        tolerance=1e-11,
        max_iterations=100,
        finite_difference_step=1e-5,
        maier_saupe_strength=CHAPTER6_SOURCE_TAIL_MAIER_SAUPE_STRENGTH,
        require_ordered=True,
    )


def _evaluate_authoritative_row(
    maximum_degree: int,
    initial_field: np.ndarray | None,
) -> tuple[Chapter6WLCSourceTailRow, np.ndarray]:
    root = _solve_refined_root(maximum_degree, initial_field)
    state = root.result.state
    density = float(state.target_molecular_density)
    field = np.asarray(state.field_coefficients, dtype=float)
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=maximum_degree,
        field_coefficients=field,
        molecular_density=density,
        angular_excluded_scale=CHAPTER6_SOURCE_TAIL_ANGULAR_EXCLUDED_SCALE,
        persistence_length=CHAPTER6_SOURCE_TAIL_PERSISTENCE_LENGTH,
        lambda_effective=root.result.lambda_effective,
        low_mode_error_bound=0.0,
    )
    lifts = (
        maximum_degree + 4,
        maximum_degree + 8,
        maximum_degree + 16,
    )
    diagnostic = evaluate_chapter6_wlc_source_lift_diagnostic(
        root,
        lift_degrees=lifts,
        beta_stacking_energy=CHAPTER6_SOURCE_TAIL_BETA_STACKING_ENERGY,
        angular_excluded_scale=CHAPTER6_SOURCE_TAIL_ANGULAR_EXCLUDED_SCALE,
        maier_saupe_strength=CHAPTER6_SOURCE_TAIL_MAIER_SAUPE_STRENGTH,
        jacobian_step=1e-6,
    )
    last = -1
    provisional = Chapter6WLCSourceTailRow(
        maximum_degree=maximum_degree,
        molecular_density=density,
        angular_excluded_scale=CHAPTER6_SOURCE_TAIL_ANGULAR_EXCLUDED_SCALE,
        maier_saupe_strength=CHAPTER6_SOURCE_TAIL_MAIER_SAUPE_STRENGTH,
        persistence_length=CHAPTER6_SOURCE_TAIL_PERSISTENCE_LENGTH,
        lambda_effective=float(root.result.lambda_effective),
        second_length_moment=float(state.second_length_moment),
        field_coefficients=np.array(field, copy=True),
        root_max_abs_residual=float(root.result.max_abs_residual),
        order_parameter=float(state.total_order_parameter),
        dominant_tail_exponent=float(state.spectral_population.tail_exponent),
        source_linf_tail_bound=float(isolation.source_tail.field_linf_tail_bound),
        source_l2_tail_bound=float(isolation.source_tail.field_l2_tail_bound),
        projected_isolation_gap=float(isolation.projected_isolation_gap),
        ritz_residual_norm=float(isolation.ritz_residual_norm),
        temple_eigenvalue_correction=float(
            isolation.temple_eigenvalue_correction
        ),
        conditional_exact_gap_lower_bound=float(
            isolation.conditional_exact_gap_lower_bound
        ),
        conditional_tail_exponent_upper_bound=float(
            isolation.conditional_tail_exponent_upper_bound
        ),
        admissible_low_mode_error_for_gap=float(
            isolation.admissible_low_mode_error_for_gap
        ),
        admissible_low_mode_error_for_normalizability=float(
            isolation.admissible_low_mode_error_for_normalizability
        ),
        jacobian_inverse_norm=float(diagnostic.jacobian_inverse_norm),
        jacobian_condition_number=float(diagnostic.jacobian_condition_number),
        lift_degrees=tuple(int(value) for value in diagnostic.lift_degrees),
        lift_low_residual_norm=float(diagnostic.low_field_residual_norms[last]),
        lift_high_residual_norm=float(diagnostic.high_field_residual_norms[last]),
        lift_mass_residual=float(diagnostic.mass_residuals[last]),
        lift_total_residual_norm=float(diagnostic.total_residual_norms[last]),
        newton_correction_indicator=float(
            diagnostic.newton_correction_indicator
        ),
        rigorous_tail_correction_indicator=float(
            diagnostic.rigorous_tail_correction_indicator
        ),
        finite_polynomial_cap=float(diagnostic.marginal.polynomial_global_cap),
        finite_marginal_minimum=float(diagnostic.marginal.sampled_minimum),
        observed_high_sector_contraction=float(
            diagnostic.observed_high_sector_contraction
        ),
        universal_harnack_high_sector_contraction=float(
            diagnostic.universal_harnack_high_sector_contraction
        ),
        root_converged=bool(root.converged),
        ordered_branch=bool(abs(state.total_order_parameter) > 1e-4),
        tails_normalizable=bool(state.spectral_population.tail_exponent < 0.0),
        source_tail_closed=bool(isolation.source_tail.closed),
        projected_generator_closed=bool(isolation.closed),
        lift_diagnostic_closed=bool(diagnostic.finite_diagnostic_closed),
        low_projection_certified=False,
        source_specific_p2_certified=False,
        newton_lipschitz_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="not_closed",
    )
    status = "closed" if _failed_gate(replace(provisional, status="closed")) is None else "not_closed"
    return replace(provisional, status=status), np.array(field, copy=True)


def _print_row(row: Chapter6WLCSourceTailRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"M2={row.second_length_moment:.12g} "
        f"lambda={row.lambda_effective:.12g} "
        f"source_linf={row.source_linf_tail_bound:.12g} "
        f"source_l2={row.source_l2_tail_bound:.12g} "
        f"projected_gap={row.projected_isolation_gap:.12g} "
        f"temple={row.temple_eigenvalue_correction:.12g} "
        f"conditional_gap={row.conditional_exact_gap_lower_bound:.12g} "
        f"tail_upper={row.conditional_tail_exponent_upper_bound:.12g} "
        f"eta_gap={row.admissible_low_mode_error_for_gap:.12g} "
        f"eta_tail={row.admissible_low_mode_error_for_normalizability:.12g} "
        f"Jinv={row.jacobian_inverse_norm:.12g} "
        f"lift_residual={row.lift_total_residual_norm:.12g} "
        f"p2_poly_cap={row.finite_polynomial_cap:.12g} "
        f"contraction_observed={row.observed_high_sector_contraction:.12g} "
        f"contraction_universal={row.universal_harnack_high_sector_contraction:.12g} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[
        [int, np.ndarray | None],
        tuple[Chapter6WLCSourceTailRow, np.ndarray],
    ] = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    degrees = (
        CHAPTER6_SOURCE_TAIL_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else CHAPTER6_SOURCE_TAIL_REFINEMENT
    )
    print(f"mode={arguments.mode}")
    rows: list[Chapter6WLCSourceTailRow] = []
    prior_field = None
    for maximum_degree in degrees:
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(maximum_degree // 2)
            count = min(len(prior_field), len(initial_field))
            initial_field[:count] = prior_field[:count]
        try:
            row, prior_field = row_evaluator(maximum_degree, initial_field)
        except (
            ArithmeticError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            print(f"source_error={type(error).__name__}")
            print("first_failed_gate=authoritative_source")
            print("check=failed: projected source row could not be generated")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=maximum_degree,
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: Chapter 6 projected source row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    if len(rows) != len(degrees):
        print("first_failed_gate=refinement_schedule")
        print("check=failed: projected source refinement schedule incomplete")
        return 1
    print("stationary_source_tail=CLOSED")
    print("projected_generator_isolation=CONDITIONAL")
    print("finite_source_lift_diagnostic=CLOSED")
    print("low_projection_certified=0")
    print("source_specific_p2_certified=0")
    print("newton_lipschitz_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: Chapter 6 projected source theorem gates closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

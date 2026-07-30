#!/usr/bin/env python3
"""Verify Chapter 6 WLC occupation-marginal smoothing bounds."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from numbers import Integral

import numpy as np

try:
    from scripts import (
        check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker,
    )
    from scripts import (
        check_chapter6_spherical_wlc_generalized_stability as generalized_checker,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
    import check_chapter6_spherical_wlc_generalized_stability as generalized_checker

from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)
from chromonic.chapter6_wlc_marginal_smoothing import (
    chapter6_isotropic_wlc_tail_bound,
    chapter6_ordered_marginal_tail_bound,
    evaluate_chapter6_marginal_smoothing_diagnostic,
)


@dataclass(frozen=True)
class Chapter6MarginalSmoothingRow:
    maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    persistence_length: float
    second_length_moment: float
    minimum_marginal_density: float
    observed_density_cap: float
    second_moment_reconstruction_error: float
    normalization_error: float
    exact_spectrum_tail_bound: float
    inverse_cube_tail_bound: float
    isotropic_inverse_cube_tail_bound: float
    finite_physical_margin: float
    exact_bound_to_margin: float
    inverse_cube_bound_to_margin: float
    pointwise_nonnegative: bool
    finite_tail_submargin: bool
    phase_closed: bool
    factorization_closed: bool
    marginal_closed: bool
    ordered_tail_closed: bool
    isotropic_tail_closed: bool
    finite_source_only: bool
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
    row: Chapter6MarginalSmoothingRow,
    *,
    expected_maximum_degree: int | None = None,
) -> str | None:
    if not isinstance(row, Chapter6MarginalSmoothingRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.angular_excluded_scale,
            row.persistence_length,
            row.second_length_moment,
            row.minimum_marginal_density,
            row.observed_density_cap,
            row.second_moment_reconstruction_error,
            row.normalization_error,
            row.exact_spectrum_tail_bound,
            row.inverse_cube_tail_bound,
            row.isotropic_inverse_cube_tail_bound,
            row.finite_physical_margin,
            row.exact_bound_to_margin,
            row.inverse_cube_bound_to_margin,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"

    degree_closed = bool(
        _valid_even_degree(row.maximum_degree)
        and (
            expected_maximum_degree is None
            or row.maximum_degree == expected_maximum_degree
        )
    )
    if not degree_closed:
        return "degree"
    if not row.phase_closed:
        return "phase_closed"
    if not row.factorization_closed:
        return "factorization_closed"

    marginal_allowance = float(
        5e-10
        * max(
            1.0,
            abs(row.second_length_moment),
            abs(row.observed_density_cap),
        )
    )
    positivity_allowance = float(
        256.0
        * np.finfo(float).eps
        * max(
            1.0,
            abs(row.minimum_marginal_density),
            abs(row.observed_density_cap),
        )
    )
    expected_pointwise = bool(
        row.minimum_marginal_density >= -positivity_allowance
    )
    marginal_closed = bool(
        row.marginal_closed
        and row.second_length_moment > 0.0
        and row.observed_density_cap > 0.0
        and row.second_moment_reconstruction_error >= 0.0
        and row.second_moment_reconstruction_error <= marginal_allowance
        and row.normalization_error >= 0.0
        and row.normalization_error <= 5e-10
        and row.pointwise_nonnegative == expected_pointwise
    )
    if not marginal_closed:
        return "marginal_reconstruction"

    try:
        ordered = chapter6_ordered_marginal_tail_bound(
            row.maximum_degree,
            row.molecular_density,
            row.angular_excluded_scale,
            row.second_length_moment,
            row.observed_density_cap,
        )
        isotropic = chapter6_isotropic_wlc_tail_bound(
            row.maximum_degree,
            row.molecular_density,
            row.angular_excluded_scale,
            row.persistence_length,
        )
    except (ArithmeticError, TypeError, ValueError):
        return "ordered_tail_formula"

    ordered_closed = bool(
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
        and row.exact_spectrum_tail_bound
        <= row.inverse_cube_tail_bound + 1e-12
    )
    if not ordered_closed:
        return "ordered_tail_formula"
    isotropic_closed = bool(
        row.isotropic_tail_closed
        and isotropic.closed
        and _close(
            row.isotropic_inverse_cube_tail_bound,
            isotropic.inverse_cube_tail_bound,
        )
    )
    if not isotropic_closed:
        return "isotropic_tail_formula"

    ratio_closed = bool(
        row.finite_physical_margin > 0.0
        and row.exact_bound_to_margin > 0.0
        and row.inverse_cube_bound_to_margin > 0.0
        and _close(
            row.exact_bound_to_margin,
            row.exact_spectrum_tail_bound / row.finite_physical_margin,
        )
        and _close(
            row.inverse_cube_bound_to_margin,
            row.inverse_cube_tail_bound / row.finite_physical_margin,
        )
        and row.finite_tail_submargin
        == (row.inverse_cube_bound_to_margin < 1.0)
    )
    if not ratio_closed:
        return "ratio_identity"

    finite_source_boundary = bool(
        row.finite_source_only
        and not row.source_continuum_certified
        and not row.marginal_cap_continuum_certified
        and not row.low_block_continuum_certified
        and not row.quotient_continuum_certified
        and not row.continuum_coercive
    )
    if not finite_source_boundary:
        return "finite_source_boundary"
    return None


def _raw_config(config):
    return raw_checker.Chapter6WLCStabilityRefinementConfig(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        reference_isotropic_density=config.reference_isotropic_density,
        reference_nematic_density=config.reference_nematic_density,
    )


def _evaluate_authoritative_row(config, initial_field):
    axisymmetric, phase, _ = raw_checker._solve_authoritative_source(
        _raw_config(config),
        initial_field,
    )
    axial_field = np.array(
        axisymmetric.result.nematic.result.state.field_coefficients,
        copy=True,
    )
    phase_closed = bool(
        phase.max_abs_residual < 1e-8
        and abs(phase.state.pressure_identity_error) < 1e-8
        and phase.state.population.tail_exponent < 0.0
    )
    raw_stability = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        phase,
        perturbation_size=2e-4,
    )
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(
        raw_stability
    )
    factorization = evaluate_chapter6_fredholm_factorization(generalized)
    diagnostic = evaluate_chapter6_marginal_smoothing_diagnostic(factorization)
    marginal = diagnostic.marginal
    ordered = diagnostic.ordered_tail
    isotropic = diagnostic.isotropic_baseline
    finite_source_only = bool(
        not diagnostic.source_continuum_certified
        and not diagnostic.marginal_cap_continuum_certified
        and not diagnostic.low_block_continuum_certified
        and not diagnostic.quotient_continuum_certified
        and not diagnostic.continuum_coercive
    )
    provisional = Chapter6MarginalSmoothingRow(
        maximum_degree=int(config.maximum_degree),
        molecular_density=ordered.molecular_density,
        angular_excluded_scale=ordered.angular_excluded_scale,
        persistence_length=isotropic.persistence_length,
        second_length_moment=ordered.second_length_moment,
        minimum_marginal_density=marginal.minimum_density,
        observed_density_cap=marginal.observed_density_cap,
        second_moment_reconstruction_error=(
            marginal.second_moment_reconstruction_error
        ),
        normalization_error=marginal.normalization_error,
        exact_spectrum_tail_bound=ordered.exact_spectrum_tail_bound,
        inverse_cube_tail_bound=ordered.inverse_cube_tail_bound,
        isotropic_inverse_cube_tail_bound=(
            isotropic.inverse_cube_tail_bound
        ),
        finite_physical_margin=diagnostic.finite_physical_margin,
        exact_bound_to_margin=diagnostic.exact_bound_to_margin,
        inverse_cube_bound_to_margin=(
            diagnostic.inverse_cube_bound_to_margin
        ),
        pointwise_nonnegative=marginal.pointwise_nonnegative,
        finite_tail_submargin=diagnostic.finite_tail_submargin,
        phase_closed=phase_closed,
        factorization_closed=factorization.closed,
        marginal_closed=marginal.algebraically_closed,
        ordered_tail_closed=ordered.closed,
        isotropic_tail_closed=isotropic.closed,
        finite_source_only=finite_source_only,
        source_continuum_certified=diagnostic.source_continuum_certified,
        marginal_cap_continuum_certified=(
            diagnostic.marginal_cap_continuum_certified
        ),
        low_block_continuum_certified=(
            diagnostic.low_block_continuum_certified
        ),
        quotient_continuum_certified=(
            diagnostic.quotient_continuum_certified
        ),
        continuum_coercive=diagnostic.continuum_coercive,
        status="pending_gate_evaluation",
    )
    failure = _failed_gate(
        provisional,
        expected_maximum_degree=int(config.maximum_degree),
    )
    return (
        replace(
            provisional,
            status="closed" if failure is None else f"failed_{failure}",
        ),
        axial_field,
    )


def _print_row(row: Chapter6MarginalSmoothingRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"d={row.angular_excluded_scale:.12g} "
        f"lp={row.persistence_length:.12g} "
        f"M2={row.second_length_moment:.12g} "
        f"p2_min={row.minimum_marginal_density:.12g} "
        f"p2_max={row.observed_density_cap:.12g} "
        f"M2_error={row.second_moment_reconstruction_error:.3e} "
        f"norm_error={row.normalization_error:.3e} "
        f"tail_exact={row.exact_spectrum_tail_bound:.12g} "
        f"tail_inverse_cube={row.inverse_cube_tail_bound:.12g} "
        f"tail_isotropic={row.isotropic_inverse_cube_tail_bound:.12g} "
        f"finite_margin={row.finite_physical_margin:.12g} "
        f"exact_ratio={row.exact_bound_to_margin:.12g} "
        f"inverse_cube_ratio={row.inverse_cube_bound_to_margin:.12g} "
        f"pointwise_nonnegative={int(row.pointwise_nonnegative):d} "
        f"submargin={int(row.finite_tail_submargin):d} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[object, np.ndarray | None], tuple[object, np.ndarray]]
    = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    configs = (
        generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[:3]
    )
    print(f"mode={arguments.mode}")
    rows: list[Chapter6MarginalSmoothingRow] = []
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
            print("check=failed: authoritative marginal-smoothing source did not close")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=int(config.maximum_degree),
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: Chapter 6 marginal-smoothing row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    if arguments.mode == "smoke":
        print("complete_refinement=SKIPPED/NOT RUN")
    expected_count = 1 if arguments.mode == "smoke" else 3
    if len(rows) != expected_count:
        print("first_failed_gate=refinement_schedule")
        print("check=failed: marginal-smoothing schedule incomplete")
        return 1

    submargin_pattern = [row.finite_tail_submargin for row in rows]
    if (
        arguments.mode == "full"
        and submargin_pattern == [False, False, True]
    ):
        high_tail_verdict = "INSUFFICIENT_AT_L4_L8/SUBMARGIN_AT_L12"
    elif all(submargin_pattern):
        high_tail_verdict = "SUBMARGIN_AT_ALL_TESTED_CUTOFFS"
    elif not any(submargin_pattern):
        high_tail_verdict = "INSUFFICIENT_AT_ALL_TESTED_CUTOFFS"
    else:
        high_tail_verdict = "MIXED_ACROSS_TESTED_CUTOFFS"
    positivity = [row.pointwise_nonnegative for row in rows]
    if all(positivity):
        positivity_verdict = "CLOSED_AT_TESTED_CUTOFFS"
    elif not any(positivity):
        positivity_verdict = "NOT_CLOSED_AT_TESTED_CUTOFFS"
    else:
        positivity_verdict = "MIXED_AT_TESTED_CUTOFFS"
    print(f"finite_interaction_high_tail={high_tail_verdict}")
    print(f"finite_marginal_positivity={positivity_verdict}")
    print(
        "continuum_coercivity="
        "OPEN/SOURCE MARGINAL-CAP LOW-BLOCK AND QUOTIENT ENCLOSURES NOT SUPPLIED"
    )
    print("check=passed: Chapter 6 WLC marginal smoothing diagnostic closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

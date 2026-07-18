#!/usr/bin/env python3
"""Verify the explicit Chapter 6 interaction-weighted angular tail bound."""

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
from chromonic.chapter6_interaction_tail import (
    chapter6_annealed_second_moment_bound,
    chapter6_onsager_weighted_tail_bound,
    evaluate_chapter6_interaction_tail_diagnostic,
)
from chromonic.chapter6_spherical_wlc import (
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)


@dataclass(frozen=True)
class Chapter6InteractionTailRow:
    maximum_degree: int
    tail_terminal_degree: int
    molecular_density: float
    tail_exponent: float
    dominant_ratio: float
    angular_excluded_scale: float
    interaction_scale: float
    observed_second_length_moment: float
    bounded_second_length_moment: float
    recurrence_weighted_tail: float
    universal_weighted_tail: float
    observed_interaction_tail_bound: float
    envelope_interaction_tail_bound: float
    finite_physical_margin: float
    observed_bound_to_margin: float
    envelope_bound_to_margin: float
    first_even_envelope_cutoff: int
    phase_closed: bool
    factorization_closed: bool
    tail_closed: bool
    moment_envelope: bool
    finite_source_only: bool
    low_block_continuum_certified: bool
    source_continuum_certified: bool
    quotient_continuum_certified: bool
    continuum_coercive: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _raw_config(config):
    return raw_checker.Chapter6WLCStabilityRefinementConfig(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        reference_isotropic_density=config.reference_isotropic_density,
        reference_nematic_density=config.reference_nematic_density,
    )


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-10, atol=1e-12))


def _valid_even_degree(value: object, minimum: int) -> bool:
    return bool(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, Integral)
        and int(value) >= minimum
        and int(value) % 2 == 0
    )


def _failed_gate(
    row: Chapter6InteractionTailRow,
    *,
    expected_maximum_degree: int | None = None,
) -> str | None:
    if not isinstance(row, Chapter6InteractionTailRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.tail_exponent,
            row.dominant_ratio,
            row.angular_excluded_scale,
            row.interaction_scale,
            row.observed_second_length_moment,
            row.bounded_second_length_moment,
            row.recurrence_weighted_tail,
            row.universal_weighted_tail,
            row.observed_interaction_tail_bound,
            row.envelope_interaction_tail_bound,
            row.finite_physical_margin,
            row.observed_bound_to_margin,
            row.envelope_bound_to_margin,
        ]
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"

    degree_closed = bool(
        _valid_even_degree(row.maximum_degree, 2)
        and _valid_even_degree(row.tail_terminal_degree, 4)
        and row.tail_terminal_degree > row.maximum_degree
        and (
            expected_maximum_degree is None
            or row.maximum_degree == expected_maximum_degree
        )
    )
    expected_tail = None
    if degree_closed:
        expected_tail = chapter6_onsager_weighted_tail_bound(
            row.maximum_degree,
            terminal_degree=row.tail_terminal_degree,
        )

    moment_domain = bool(
        row.molecular_density > 0.0 and row.tail_exponent < 0.0
    )
    expected_moment = None
    if moment_domain:
        expected_moment = chapter6_annealed_second_moment_bound(
            row.molecular_density,
            row.tail_exponent,
        )

    first_cutoff_closed = bool(
        _valid_even_degree(row.first_even_envelope_cutoff, 2)
        and row.finite_physical_margin > 0.0
        and row.interaction_scale > 0.0
        and row.bounded_second_length_moment > 0.0
    )
    if first_cutoff_closed:
        cutoff = row.first_even_envelope_cutoff
        prefactor = row.interaction_scale * row.bounded_second_length_moment
        first_bound = prefactor * (1.0 / cutoff + 1.0 / (4.0 * cutoff**2))
        previous_bound = math.inf
        if cutoff > 2:
            previous = cutoff - 2
            previous_bound = prefactor * (
                1.0 / previous + 1.0 / (4.0 * previous**2)
            )
        first_cutoff_closed = bool(
            first_bound < row.finite_physical_margin
            and previous_bound >= row.finite_physical_margin
        )

    checks = (
        ("phase_closed", row.phase_closed),
        ("factorization_closed", row.factorization_closed),
        (
            "tail_closed",
            degree_closed
            and expected_tail is not None
            and row.tail_closed
            and expected_tail.closed
            and _close(
                row.recurrence_weighted_tail,
                expected_tail.recurrence_tail_upper_bound,
            )
            and _close(
                row.universal_weighted_tail,
                expected_tail.universal_tail_upper_bound,
            ),
        ),
        (
            "moment_envelope",
            moment_domain
            and expected_moment is not None
            and row.observed_second_length_moment > 0.0
            and row.bounded_second_length_moment
            >= row.observed_second_length_moment
            and _close(
                row.dominant_ratio,
                expected_moment.dominant_ratio,
            )
            and _close(
                row.bounded_second_length_moment,
                expected_moment.second_length_moment_upper_bound,
            )
            and row.moment_envelope,
        ),
        (
            "finite_physical_margin",
            row.finite_physical_margin > 0.0
            and row.angular_excluded_scale > 0.0
            and _close(
                row.interaction_scale,
                2.0
                * row.angular_excluded_scale
                * row.molecular_density,
            )
            and row.observed_interaction_tail_bound > 0.0
            and row.envelope_interaction_tail_bound
            >= row.observed_interaction_tail_bound
            and row.observed_bound_to_margin > 0.0
            and row.envelope_bound_to_margin
            >= row.observed_bound_to_margin
            and _close(
                row.observed_interaction_tail_bound,
                row.interaction_scale
                * row.observed_second_length_moment
                * row.recurrence_weighted_tail,
            )
            and _close(
                row.envelope_interaction_tail_bound,
                row.interaction_scale
                * row.bounded_second_length_moment
                * row.recurrence_weighted_tail,
            )
            and _close(
                row.observed_bound_to_margin,
                row.observed_interaction_tail_bound
                / row.finite_physical_margin,
            )
            and _close(
                row.envelope_bound_to_margin,
                row.envelope_interaction_tail_bound
                / row.finite_physical_margin,
            )
            and first_cutoff_closed,
        ),
        (
            "finite_source_only",
            row.finite_source_only
            and not row.low_block_continuum_certified
            and not row.source_continuum_certified
            and not row.quotient_continuum_certified
            and not row.continuum_coercive,
        ),
    )
    return next((name for name, closed in checks if not closed), None)


def _evaluate_authoritative_row(config, initial_field):
    axisymmetric, source, coexistence = raw_checker._solve_authoritative_source(
        _raw_config(config),
        initial_field_coefficients=initial_field,
    )
    axial_field = np.asarray(
        axisymmetric.result.nematic.result.state.field_coefficients,
        dtype=float,
    )
    raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(raw)
    factorization = evaluate_chapter6_fredholm_factorization(generalized)
    diagnostic = evaluate_chapter6_interaction_tail_diagnostic(factorization)
    state = generalized.source.reduced_hessian.source.state
    phase_closed = bool(
        axisymmetric.converged
        and axisymmetric.transition_direction == "isotropic_to_nematic"
        and axisymmetric.result.max_abs_residual < 2e-9
        and source.max_abs_residual < 1e-8
        and abs(source.state.pressure_identity_error) < 1e-8
        and coexistence.max_abs_residual < 5e-8
        and coexistence.tails_normalizable
    )
    moment_upper = (
        diagnostic.annealed_moment_bound.second_length_moment_upper_bound
    )
    moment_allowance = float(
        512.0
        * np.finfo(float).eps
        * max(1.0, diagnostic.observed_second_length_moment, moment_upper)
    )
    finite_source_only = bool(
        not diagnostic.low_block_continuum_certified
        and not diagnostic.source_continuum_certified
        and not diagnostic.quotient_continuum_certified
        and not diagnostic.continuum_coercive
    )
    provisional = Chapter6InteractionTailRow(
        maximum_degree=int(config.maximum_degree),
        tail_terminal_degree=diagnostic.onsager_tail.terminal_degree,
        molecular_density=diagnostic.source.molecular_density,
        tail_exponent=state.population.tail_exponent,
        dominant_ratio=diagnostic.annealed_moment_bound.dominant_ratio,
        angular_excluded_scale=state.geometry.angular_excluded_scale,
        interaction_scale=(
            2.0
            * state.geometry.angular_excluded_scale
            * diagnostic.source.molecular_density
        ),
        observed_second_length_moment=(
            diagnostic.observed_second_length_moment
        ),
        bounded_second_length_moment=moment_upper,
        recurrence_weighted_tail=(
            diagnostic.onsager_tail.recurrence_tail_upper_bound
        ),
        universal_weighted_tail=(
            diagnostic.onsager_tail.universal_tail_upper_bound
        ),
        observed_interaction_tail_bound=(
            diagnostic.observed_moment_tail_bound
        ),
        envelope_interaction_tail_bound=(
            diagnostic.scalar_envelope_tail_bound
        ),
        finite_physical_margin=diagnostic.finite_physical_margin,
        observed_bound_to_margin=diagnostic.observed_bound_to_margin,
        envelope_bound_to_margin=diagnostic.envelope_bound_to_margin,
        first_even_envelope_cutoff=diagnostic.first_even_envelope_cutoff,
        phase_closed=phase_closed,
        factorization_closed=factorization.closed,
        tail_closed=diagnostic.onsager_tail.closed,
        moment_envelope=bool(
            diagnostic.observed_second_length_moment
            <= moment_upper + moment_allowance
        ),
        finite_source_only=finite_source_only,
        low_block_continuum_certified=(
            diagnostic.low_block_continuum_certified
        ),
        source_continuum_certified=diagnostic.source_continuum_certified,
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


def _print_row(row: Chapter6InteractionTailRow) -> None:
    print(
        f"row L={row.maximum_degree:d} M={row.molecular_density:.12g} "
        f"tau={row.tail_exponent:.12g} "
        f"d={row.angular_excluded_scale:.12g} "
        f"M2={row.observed_second_length_moment:.12g} "
        f"M2_bound={row.bounded_second_length_moment:.12g} "
        f"tail_recurrence={row.recurrence_weighted_tail:.12g} "
        f"tail_universal={row.universal_weighted_tail:.12g} "
        f"observed_bound={row.observed_interaction_tail_bound:.12g} "
        f"envelope_bound={row.envelope_interaction_tail_bound:.12g} "
        f"finite_margin={row.finite_physical_margin:.12g} "
        f"observed_ratio={row.observed_bound_to_margin:.12g} "
        f"envelope_ratio={row.envelope_bound_to_margin:.12g} "
        f"first_even_cutoff={row.first_even_envelope_cutoff:d} "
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
    rows = []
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
            print("check=failed: authoritative interaction-tail source did not close")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=int(config.maximum_degree),
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: Chapter 6 interaction-tail row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    if arguments.mode == "smoke":
        print("complete_refinement=SKIPPED/NOT RUN")
    expected_count = 1 if arguments.mode == "smoke" else 3
    if len(rows) != expected_count:
        print("first_failed_gate=refinement_schedule")
        print("check=failed: interaction-tail schedule incomplete")
        return 1
    universal_tail_insufficient = [
        (
            row.interaction_scale
            * row.bounded_second_length_moment
            * row.universal_weighted_tail
        )
        >= row.finite_physical_margin
        for row in rows
    ]
    if all(universal_tail_insufficient):
        verdict = "INSUFFICIENT_AT_TESTED_CUTOFF"
    elif not any(universal_tail_insufficient):
        verdict = "SUFFICIENT_FINITE_SOURCE_TAIL_AT_TESTED_CUTOFF"
    else:
        verdict = "MIXED_FINITE_SOURCE_TAIL_ACROSS_TESTED_CUTOFFS"
    print(f"universal_tail_verdict={verdict}")
    print(
        "continuum_coercivity="
        "OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED"
    )
    print("check=passed: Chapter 6 interaction tail diagnostic closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

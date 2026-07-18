#!/usr/bin/env python3
"""Rebaseline Chapter 6 WLC sources after stabilizing the Onsager spectrum."""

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

from chromonic.chapter6_wlc_shifted_occupation import (
    evaluate_chapter6_projected_shifted_occupation,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
    evaluate_chapter6_wlc_source_lift_diagnostic,
)
from chromonic.odf import onsager_legendre_eigenvalue


CHAPTER6_SPECTRUM_SOURCE_DEGREES = (20, 40, 60)
CHAPTER6_SPECTRUM_LIFT_DEGREES = (80, 100, 120)
CHAPTER6_SPECTRUM_TERMINAL_DEGREE = 120
CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_SPECTRUM_BETA_STACKING_ENERGY = 0.3
CHAPTER6_SPECTRUM_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_SPECTRUM_FORMULA_TOLERANCE = 5e-12
CHAPTER6_SPECTRUM_RECURRENCE_TOLERANCE = 5e-13
CHAPTER6_SPECTRUM_LIFT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Chapter6WLCSpectrumRebaselineRow:
    maximum_degree: int
    molecular_density: float
    second_length_moment: float
    lambda_effective: float
    root_max_abs_residual: float
    order_parameter: float
    maximum_spectrum_relative_error: float
    maximum_recurrence_error: float
    lift_degrees: tuple[int, ...]
    lift_high_residuals: tuple[float, ...]
    source_linf_tail_bound: float
    shifted_raw_maximum: float
    shifted_cap: float
    contraction_threshold: float
    contraction_ratio: float
    high_degree_spectrum_negative: bool
    root_converged: bool
    ordered_branch: bool
    source_tail_closed: bool
    shifted_occupation_closed: bool
    lift_closed: bool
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


def _independent_even_spectrum(degree: int) -> float:
    n = degree // 2
    log_magnitude = (
        math.log(math.pi)
        + math.lgamma(2 * n + 1)
        + math.lgamma(2 * n - 1)
        - (4 * n + 1) * math.log(2.0)
        - 2.0 * math.lgamma(n + 1)
        - math.lgamma(n)
        - math.lgamma(n + 2)
    )
    return -math.exp(log_magnitude)


def _spectrum_errors() -> tuple[float, float, bool]:
    degrees = range(2, CHAPTER6_SPECTRUM_TERMINAL_DEGREE + 2, 2)
    values = np.asarray(
        [onsager_legendre_eigenvalue(degree) for degree in degrees],
        dtype=float,
    )
    expected = np.asarray(
        [_independent_even_spectrum(degree) for degree in degrees],
        dtype=float,
    )
    relative = np.abs(values - expected) / np.abs(expected)
    recurrence_errors = []
    for degree, previous, current in zip(
        range(4, CHAPTER6_SPECTRUM_TERMINAL_DEGREE + 2, 2),
        values[:-1],
        values[1:],
    ):
        n = degree // 2
        expected_ratio = (
            (2 * n - 3) * (2 * n - 1) / (4.0 * n * (n + 1))
        )
        recurrence_errors.append(abs(current / previous - expected_ratio))
    return (
        float(np.max(relative)),
        float(np.max(recurrence_errors)),
        bool(np.all(values < 0.0)),
    )


def _failed_gate(
    row: Chapter6WLCSpectrumRebaselineRow,
    *,
    expected_maximum_degree: int | None = None,
    expected_contractive: bool | None = None,
) -> str | None:
    if not isinstance(row, Chapter6WLCSpectrumRebaselineRow):
        return "row_finite"
    finite = np.asarray(
        [
            row.molecular_density,
            row.second_length_moment,
            row.lambda_effective,
            row.root_max_abs_residual,
            row.order_parameter,
            row.maximum_spectrum_relative_error,
            row.maximum_recurrence_error,
            row.source_linf_tail_bound,
            row.shifted_raw_maximum,
            row.shifted_cap,
            row.contraction_threshold,
            row.contraction_ratio,
            *row.lift_high_residuals,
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
    if not row.high_degree_spectrum_negative:
        return "spectrum_sign"
    if not (
        row.maximum_spectrum_relative_error >= 0.0
        and row.maximum_spectrum_relative_error
        < CHAPTER6_SPECTRUM_FORMULA_TOLERANCE
    ):
        return "spectrum_formula"
    if not (
        row.maximum_recurrence_error >= 0.0
        and row.maximum_recurrence_error
        < CHAPTER6_SPECTRUM_RECURRENCE_TOLERANCE
    ):
        return "spectrum_recurrence"
    if not (
        row.root_converged
        and row.root_max_abs_residual >= 0.0
        and row.root_max_abs_residual < 1e-8
    ):
        return "root"
    if not row.ordered_branch or abs(row.order_parameter) <= 1e-4:
        return "ordered_branch"

    if row.maximum_degree == 60:
        if row.lift_degrees != CHAPTER6_SPECTRUM_LIFT_DEGREES:
            return "lift_schedule"
        residuals = np.asarray(row.lift_high_residuals, dtype=float)
        if not (
            row.lift_closed
            and residuals.shape == (len(CHAPTER6_SPECTRUM_LIFT_DEGREES),)
            and np.all(residuals >= 0.0)
            and float(np.max(residuals)) < CHAPTER6_SPECTRUM_LIFT_TOLERANCE
            and residuals[-1] <= residuals[0] + 1e-10
        ):
            return "lift_residual"
    elif not (
        row.lift_degrees == ()
        and row.lift_high_residuals == ()
        and row.lift_closed
    ):
        return "lift_schedule"

    try:
        source = chapter6_axisymmetric_source_tail_bound(
            row.maximum_degree,
            row.molecular_density,
            CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE,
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
        row.shifted_occupation_closed
        and row.shifted_raw_maximum > 0.0
        and row.shifted_cap > 0.0
        and _close(
            row.shifted_cap,
            row.shifted_raw_maximum / row.molecular_density,
        )
    ):
        return "shifted_cap_identity"

    expected_threshold = float(
        1.0
        / (
            2.0
            * CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE
            * row.second_length_moment
            * -onsager_legendre_eigenvalue(row.maximum_degree + 2)
        )
    )
    if not _close(row.contraction_threshold, expected_threshold):
        return "contraction_threshold"
    if not _close(
        row.contraction_ratio,
        row.shifted_cap / row.contraction_threshold,
    ):
        return "contraction_identity"
    if (
        expected_contractive is not None
        and bool(row.contraction_ratio < 1.0) != expected_contractive
    ):
        return "refinement_crossing"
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


@lru_cache(maxsize=3)
def _evaluate_authoritative_row(
    maximum_degree: int,
) -> Chapter6WLCSpectrumRebaselineRow:
    root = shifted_checker._authoritative_roots()[maximum_degree]
    state = root.result.state
    density = float(state.target_molecular_density)
    second_moment = float(state.second_length_moment)
    formula_error, recurrence_error, negative = _spectrum_errors()
    source = chapter6_axisymmetric_source_tail_bound(
        maximum_degree,
        density,
        CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE,
    )
    occupation = evaluate_chapter6_projected_shifted_occupation(
        root,
        field_error_bound=source.field_linf_tail_bound,
        transfer_maximum_degree=maximum_degree + 60,
    )
    threshold = float(
        1.0
        / (
            2.0
            * CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE
            * second_moment
            * -onsager_legendre_eigenvalue(maximum_degree + 2)
        )
    )

    lift_degrees: tuple[int, ...] = ()
    lift_residuals: tuple[float, ...] = ()
    lift_closed = True
    if maximum_degree == 60:
        lift = evaluate_chapter6_wlc_source_lift_diagnostic(
            root,
            lift_degrees=CHAPTER6_SPECTRUM_LIFT_DEGREES,
            beta_stacking_energy=CHAPTER6_SPECTRUM_BETA_STACKING_ENERGY,
            angular_excluded_scale=CHAPTER6_SPECTRUM_ANGULAR_EXCLUDED_SCALE,
            maier_saupe_strength=CHAPTER6_SPECTRUM_MAIER_SAUPE_STRENGTH,
        )
        lift_degrees = tuple(int(value) for value in lift.lift_degrees)
        lift_residuals = tuple(
            float(value) for value in lift.high_field_residual_norms
        )
        lift_closed = bool(lift.finite_diagnostic_closed)

    provisional = Chapter6WLCSpectrumRebaselineRow(
        maximum_degree=maximum_degree,
        molecular_density=density,
        second_length_moment=second_moment,
        lambda_effective=float(root.result.lambda_effective),
        root_max_abs_residual=float(root.result.max_abs_residual),
        order_parameter=float(state.total_order_parameter),
        maximum_spectrum_relative_error=formula_error,
        maximum_recurrence_error=recurrence_error,
        lift_degrees=lift_degrees,
        lift_high_residuals=lift_residuals,
        source_linf_tail_bound=float(source.field_linf_tail_bound),
        shifted_raw_maximum=float(occupation.sampled_maximum),
        shifted_cap=float(occupation.finite_projected_p2_cap),
        contraction_threshold=threshold,
        contraction_ratio=float(
            occupation.finite_projected_p2_cap / threshold
        ),
        high_degree_spectrum_negative=negative,
        root_converged=bool(root.converged),
        ordered_branch=bool(abs(state.total_order_parameter) > 1e-4),
        source_tail_closed=bool(source.closed),
        shifted_occupation_closed=bool(
            occupation.comparison_theorem_closed
            and occupation.finite_projected_algebra_closed
        ),
        lift_closed=lift_closed,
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
        expected_contractive=expected,
    ) is None
    return replace(provisional, status="closed" if closed else "not_closed")


def _print_row(row: Chapter6WLCSpectrumRebaselineRow) -> None:
    lifts = ",".join(f"{value:.6g}" for value in row.lift_high_residuals)
    print(
        f"row L={row.maximum_degree:d} "
        f"root_residual={row.root_max_abs_residual:.12g} "
        f"S={row.order_parameter:.12g} "
        f"spectrum_rel={row.maximum_spectrum_relative_error:.12g} "
        f"recurrence_error={row.maximum_recurrence_error:.12g} "
        f"source_linf={row.source_linf_tail_bound:.12g} "
        f"cap={row.shifted_cap:.12g} "
        f"threshold={row.contraction_threshold:.12g} "
        f"contraction={row.contraction_ratio:.12g} "
        f"lift_high=[{lifts}] status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[int], Chapter6WLCSpectrumRebaselineRow] = (
        _evaluate_authoritative_row
    ),
) -> int:
    arguments = _arguments(argv)
    degrees = (
        (60,)
        if arguments.mode == "smoke"
        else CHAPTER6_SPECTRUM_SOURCE_DEGREES
    )
    print(f"mode={arguments.mode}")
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
            print("check=failed: spectrum rebaseline row could not be generated")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=degree,
            expected_contractive=bool(degree >= 40),
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: spectrum rebaseline row did not close")
            return 1
        _print_row(row)

    print("stable_onsager_spectrum=CLOSED")
    print("corrected_source_lift=CLOSED")
    print(
        "corrected_finite_crossing="
        "CLOSED/L20_OPEN_L40_L60_CONTRACTIVE"
    )
    print("low_projection_certified=0")
    print("reference_transfer_enclosed=0")
    print("source_specific_p2_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: Chapter 6 WLC spectrum rebaseline gates closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

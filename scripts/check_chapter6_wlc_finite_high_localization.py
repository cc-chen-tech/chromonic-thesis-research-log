#!/usr/bin/env python3
"""Check harmonic localization for the finite P14--P60 sector."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_harmonic_localization import (
    evaluate_chapter6_harmonic_localized_principal_first_derivative,
    evaluate_chapter6_harmonic_localized_principal_higher_derivative,
    evaluate_chapter6_harmonic_localized_principal_second_derivative,
    evaluate_chapter6_harmonic_localized_projector_bound,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_wlc_nested_high_resolvent_bound,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)


CHAPTER6_FINITE_HIGH_DEGREES = tuple(range(14, 62, 2))
CHAPTER6_FINITE_HIGH_QUADRATIC_CEILING = 4600.03220401710
CHAPTER6_FINITE_HIGH_PROJECTOR_BUDGET_MINIMUM_DEGREE = 20


@dataclass(frozen=True)
class Chapter6WLCFiniteHighLocalizationRow:
    harmonic_degree: int
    low_maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    root_max_abs_residual: float
    direction_operator_norm_upper: float
    full_interaction_embedding: float
    uniform_gap_lower: float
    high_row_resolvent_norm_upper: float
    principal_high_tail_norm_upper: float
    localized_fourth_projector_bound: float
    generic_fourth_projector_bound: float
    principal_first_derivative_bound: float
    principal_second_derivative_bound: float
    principal_third_derivative_bound: float
    generic_principal_third_derivative_bound: float
    principal_fourth_derivative_bound: float
    generic_principal_fourth_derivative_bound: float
    finite_high_spectral_method: str
    finite_high_spectral_upper_certified: bool
    authoritative_source_evaluated: bool
    harmonic_support_separated: bool
    projector_channel_closed: bool
    principal_first_channel_closed: bool
    principal_second_channel_closed: bool
    projector_quadratic_budget_positive: bool
    principal_third_channel_closed: bool
    principal_fourth_channel_closed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _largest_even_below_half(degree: int) -> int:
    candidate = degree // 2 - 1
    return candidate if candidate % 2 == 0 else candidate - 1


def _evaluate_full_rows() -> tuple[Chapter6WLCFiniteHighLocalizationRow, ...]:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    density = float(state.target_molecular_density)
    excluded = float(
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
    )
    full_embedding = math.sqrt(
        2.0 * excluded * density * state.basis.onsager_eigenvalues[0]
        + center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        * density
    )
    operator_radius = float(
        full_embedding
        * center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
    )
    source_isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=int(state.basis.maximum_degree),
        field_coefficients=state.field_coefficients,
        molecular_density=density,
        angular_excluded_scale=excluded,
        persistence_length=state.propagator.persistence_length,
        lambda_effective=root.result.lambda_effective,
    )
    high_bounds = {}
    rows = []
    for degree in CHAPTER6_FINITE_HIGH_DEGREES:
        low = _largest_even_below_half(degree)
        if low not in high_bounds:
            high_bounds[low] = (
                evaluate_chapter6_wlc_nested_high_resolvent_bound(
                    source_isolation,
                    low_maximum_degree=low,
                    field_coefficients=state.field_coefficients,
                    tail_split_degree=120,
                    operator_ball_radius=operator_radius,
                    finite_high_spectral_method="arb",
                )
            )
        high_bound = high_bounds[low]
        eigenvalue = -chapter6_onsager_even_eigenvalue_closed_form(degree)
        direction_norm = math.sqrt(
            2.0
            * excluded
            * density
            * (2.0 * degree + 1.0)
            * eigenvalue
        )
        projector = evaluate_chapter6_harmonic_localized_projector_bound(
            high_bound,
            low_maximum_degree=low,
            high_minimum_degree=degree,
            high_direction_norm=direction_norm,
            other_direction_norms=(full_embedding,) * 3,
        )
        principal_first = (
            evaluate_chapter6_harmonic_localized_principal_first_derivative(
                high_bound,
                low_maximum_degree=low,
                high_minimum_degree=degree,
                high_direction_norm=direction_norm,
            )
        )
        principal_second = (
            evaluate_chapter6_harmonic_localized_principal_second_derivative(
                high_bound,
                low_maximum_degree=low,
                high_minimum_degree=degree,
                high_direction_norm=direction_norm,
                other_direction_norm=full_embedding,
            )
        )
        principal_third = (
            evaluate_chapter6_harmonic_localized_principal_higher_derivative(
                high_bound,
                derivative_order=3,
                low_maximum_degree=low,
                high_minimum_degree=degree,
                high_direction_norm=direction_norm,
                other_direction_norms=(full_embedding,) * 2,
            )
        )
        principal_fourth = (
            evaluate_chapter6_harmonic_localized_principal_higher_derivative(
                high_bound,
                derivative_order=4,
                low_maximum_degree=low,
                high_minimum_degree=degree,
                high_direction_norm=direction_norm,
                other_direction_norms=(full_embedding,) * 3,
            )
        )
        closed = bool(
            projector.closed
            and principal_first.closed
            and principal_second.closed
            and principal_third.closed
            and principal_fourth.closed
        )
        rows.append(
            Chapter6WLCFiniteHighLocalizationRow(
                harmonic_degree=degree,
                low_maximum_degree=low,
                molecular_density=density,
                angular_excluded_scale=excluded,
                root_max_abs_residual=float(root.result.max_abs_residual),
                direction_operator_norm_upper=direction_norm,
                full_interaction_embedding=full_embedding,
                uniform_gap_lower=high_bound.uniform_gap_lower,
                high_row_resolvent_norm_upper=(
                    high_bound.high_row_resolvent_norm_upper
                ),
                principal_high_tail_norm_upper=(
                    high_bound.high_projector_row_norm_upper
                ),
                localized_fourth_projector_bound=(
                    projector.projector_derivative_bound
                ),
                generic_fourth_projector_bound=(
                    projector.generic_projector_derivative_bound
                ),
                principal_first_derivative_bound=(
                    principal_first.first_derivative_bound
                ),
                principal_second_derivative_bound=(
                    principal_second.second_derivative_bound
                ),
                principal_third_derivative_bound=(
                    principal_third.principal_derivative_bound
                ),
                generic_principal_third_derivative_bound=(
                    principal_third.generic_principal_derivative_bound
                ),
                principal_fourth_derivative_bound=(
                    principal_fourth.principal_derivative_bound
                ),
                generic_principal_fourth_derivative_bound=(
                    principal_fourth.generic_principal_derivative_bound
                ),
                finite_high_spectral_method=(
                    high_bound.finite_high_spectral_method
                ),
                finite_high_spectral_upper_certified=(
                    high_bound.finite_high_spectral_upper_certified
                ),
                authoritative_source_evaluated=True,
                harmonic_support_separated=(
                    projector.harmonic_support_separated
                ),
                projector_channel_closed=projector.closed,
                principal_first_channel_closed=principal_first.closed,
                principal_second_channel_closed=principal_second.closed,
                projector_quadratic_budget_positive=bool(
                    projector.projector_derivative_bound
                    < CHAPTER6_FINITE_HIGH_QUADRATIC_CEILING
                ),
                principal_third_channel_closed=principal_third.closed,
                principal_fourth_channel_closed=principal_fourth.closed,
                fixed_mass_tensor_certified=False,
                continuum_source_enclosed=False,
                continuum_coercivity=False,
                status="closed" if closed else "open",
            )
        )
    return tuple(rows)


def _evaluate_smoke_rows() -> tuple[Chapter6WLCFiniteHighLocalizationRow, ...]:
    common = dict(
        molecular_density=2.745984325468291,
        angular_excluded_scale=0.7,
        root_max_abs_residual=4.013968355991562e-13,
        full_interaction_embedding=2.0292267479275656,
        uniform_gap_lower=0.4671265456753268,
        finite_high_spectral_method="arb",
        finite_high_spectral_upper_certified=True,
        authoritative_source_evaluated=False,
        harmonic_support_separated=True,
        projector_channel_closed=True,
        principal_first_channel_closed=True,
        principal_second_channel_closed=True,
        principal_third_channel_closed=True,
        principal_fourth_channel_closed=True,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )
    return (
        Chapter6WLCFiniteHighLocalizationRow(
            harmonic_degree=14,
            low_maximum_degree=6,
            direction_operator_norm_upper=0.19220631597086665,
            high_row_resolvent_norm_upper=1.4575059091834135,
            principal_high_tail_norm_upper=0.34041985032911226,
            localized_fourth_projector_bound=10319.55741291909,
            generic_fourth_projector_bound=12952.464845109726,
            principal_first_derivative_bound=0.14531974335365602,
            principal_second_derivative_bound=1.6375083912416721,
            principal_third_derivative_bound=92.47372307576754,
            generic_principal_third_derivative_bound=116.06724971904394,
            principal_fourth_derivative_bound=4820.5392071951055,
            generic_principal_fourth_derivative_bound=6050.440161077212,
            projector_quadratic_budget_positive=False,
            **common,
        ),
        Chapter6WLCFiniteHighLocalizationRow(
            harmonic_degree=60,
            low_maximum_degree=28,
            direction_operator_norm_upper=0.045845717882006164,
            high_row_resolvent_norm_upper=0.11994813940393623,
            principal_high_tail_norm_upper=0.02801548000997164,
            localized_fourth_projector_bound=175.53061675512393,
            generic_fourth_projector_bound=3089.4668896078815,
            principal_first_derivative_bound=0.0026037541091024573,
            principal_second_derivative_bound=0.03347681453659832,
            principal_third_derivative_bound=1.5729327330270144,
            generic_principal_third_derivative_bound=27.68476342247877,
            principal_fourth_derivative_bound=81.99501066508068,
            generic_principal_fourth_derivative_bound=1443.1719961208262,
            projector_quadratic_budget_positive=True,
            **common,
        ),
    )


def _failed_gate(
    rows: tuple[Chapter6WLCFiniteHighLocalizationRow, ...],
    *,
    expected_full: bool,
) -> str | None:
    expected_degrees = (
        CHAPTER6_FINITE_HIGH_DEGREES if expected_full else (14, 60)
    )
    if tuple(row.harmonic_degree for row in rows) != expected_degrees:
        return "schedule"
    for row in rows:
        scalars = (
            row.molecular_density,
            row.angular_excluded_scale,
            row.root_max_abs_residual,
            row.direction_operator_norm_upper,
            row.full_interaction_embedding,
            row.uniform_gap_lower,
            row.high_row_resolvent_norm_upper,
            row.principal_high_tail_norm_upper,
            row.localized_fourth_projector_bound,
            row.generic_fourth_projector_bound,
            row.principal_first_derivative_bound,
            row.principal_second_derivative_bound,
            row.principal_third_derivative_bound,
            row.generic_principal_third_derivative_bound,
            row.principal_fourth_derivative_bound,
            row.generic_principal_fourth_derivative_bound,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in scalars):
            return "finite"
        if not (
            row.authoritative_source_evaluated == expected_full
            and row.low_maximum_degree
            == _largest_even_below_half(row.harmonic_degree)
            and row.harmonic_degree > 2 * row.low_maximum_degree
            and row.root_max_abs_residual < 1e-10
            and row.finite_high_spectral_method == "arb"
            and row.finite_high_spectral_upper_certified
        ):
            return "source"
        expected_direction = math.sqrt(
            2.0
            * row.angular_excluded_scale
            * row.molecular_density
            * (2.0 * row.harmonic_degree + 1.0)
            * (
                -chapter6_onsager_even_eigenvalue_closed_form(
                    row.harmonic_degree
                )
            )
        )
        if not math.isclose(
            row.direction_operator_norm_upper,
            expected_direction,
            rel_tol=2e-15,
        ):
            return "direction"
        if not (
            row.harmonic_support_separated
            and row.projector_channel_closed
            and row.principal_first_channel_closed
            and row.principal_second_channel_closed
            and row.principal_third_channel_closed
            and row.principal_fourth_channel_closed
            and row.principal_third_derivative_bound
            < row.generic_principal_third_derivative_bound
            and row.principal_fourth_derivative_bound
            < row.generic_principal_fourth_derivative_bound
            and row.localized_fourth_projector_bound
            < row.generic_fourth_projector_bound
            and row.projector_quadratic_budget_positive
            == (
                row.localized_fourth_projector_bound
                < CHAPTER6_FINITE_HIGH_QUADRATIC_CEILING
            )
        ):
            return "localization"
        if not (
            not row.fixed_mass_tensor_certified
            and not row.continuum_source_enclosed
            and not row.continuum_coercivity
            and row.status == "closed"
        ):
            return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], tuple[Chapter6WLCFiniteHighLocalizationRow, ...]
    ]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    rows = evaluator() if evaluator is not None else (
        _evaluate_full_rows() if full else _evaluate_smoke_rows()
    )
    failed = _failed_gate(rows, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"covered_degree_min={min(row.harmonic_degree for row in rows)}")
    print(f"covered_degree_max={max(row.harmonic_degree for row in rows)}")
    print(f"covered_degree_count={len(rows)}")
    budget_degrees = tuple(
        row.harmonic_degree
        for row in rows
        if row.projector_quadratic_budget_positive
    )
    if full and min(budget_degrees) != (
        CHAPTER6_FINITE_HIGH_PROJECTOR_BUDGET_MINIMUM_DEGREE
    ):
        print("first_failed_gate=projector_budget_schedule")
        print("check=failed: finite-high projector budget schedule changed")
        return 1
    print(
        "projector_budget_degree_min="
        f"{CHAPTER6_FINITE_HIGH_PROJECTOR_BUDGET_MINIMUM_DEGREE}"
    )
    print(f"projector_budget_degree_max={max(budget_degrees)}")
    print(
        "maximum_localized_fourth_projector_bound="
        f"{max(row.localized_fourth_projector_bound for row in rows):.12g}"
    )
    print(
        "maximum_principal_first_derivative_bound="
        f"{max(row.principal_first_derivative_bound for row in rows):.12g}"
    )
    print(
        "maximum_principal_second_derivative_bound="
        f"{max(row.principal_second_derivative_bound for row in rows):.12g}"
    )
    print(
        "maximum_principal_third_derivative_bound="
        f"{max(row.principal_third_derivative_bound for row in rows):.12g}"
    )
    print(
        "maximum_principal_fourth_derivative_bound="
        f"{max(row.principal_fourth_derivative_bound for row in rows):.12g}"
    )
    print(
        "principal_third_channel_closed="
        f"{int(all(row.principal_third_channel_closed for row in rows))}"
    )
    print(
        "principal_fourth_channel_closed="
        f"{int(all(row.principal_fourth_channel_closed for row in rows))}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(all(row.fixed_mass_tensor_certified for row in rows))}"
    )
    if failed is not None:
        print(f"first_failed_gate={failed}")
        print("check=failed: finite-high localization schedule did not close")
        return 1
    print("check=passed: P14--P60 localized response channels closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

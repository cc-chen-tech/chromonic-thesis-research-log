#!/usr/bin/env python3
"""Check the dimension-free transverse bound and its fixed-mass budget."""

from __future__ import annotations

from dataclasses import dataclass
import math

from chromonic.chapter6_wlc_fixed_mass_reduction import (
    chapter6_transport_reduced_multiplier_bounds,
    evaluate_chapter6_wlc_one_high_fixed_mass_reduction,
)
from chromonic.chapter6_wlc_principal_gauge import (
    chapter6_dimension_free_transverse_mixed_derivative_prefactor,
    evaluate_chapter6_wlc_dimension_free_transverse_bound,
)


@dataclass(frozen=True)
class Chapter6WLCDimensionFreeTransverseRow:
    analytic_fraction: float
    projector_leakage_upper: float
    transverse_decay_rate: float
    transverse_derivative_prefactors: tuple[float, float, float, float]
    transported_reduced_multiplier_bounds: tuple[float, float, float]
    nondecaying_fourth_subtotal: float
    remaining_transverse_allowance: float
    transverse_fourth_charge: float
    complete_independent_fourth_bound: float
    dimension_free_semigroup_bound_closed: bool
    independent_transverse_budget_positive: bool
    transverse_semigroup_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    proof_route: str
    status: str


def _evaluate_row() -> Chapter6WLCDimensionFreeTransverseRow:
    gap = 1.3690089808940404
    high_embedding = 0.718335285742859
    full_embedding = 2.0292267479275656
    analytic_fraction = 0.1743
    certificate = evaluate_chapter6_wlc_dimension_free_transverse_bound(
        uniform_spectral_gap_lower=gap,
        analytic_fraction=analytic_fraction,
    )
    prefactors = tuple(
        chapter6_dimension_free_transverse_mixed_derivative_prefactor(
            certificate,
            (high_embedding,) + (full_embedding,) * common_order,
        )
        for common_order in range(4)
    )
    transported = chapter6_transport_reduced_multiplier_bounds(
        source_reduced_multiplier_bounds=(
            0.0652786782597,
            0.0688407310114,
            0.128932984861,
        ),
        energy_radius=0.012319963762320953,
        multiplier_higher_derivative_bounds=(
            0.8768144824349006,
            16.620399281872906,
            2165.3239775128964,
        ),
        principal_higher_derivative_bounds=(
            6.015681784374494,
            53.500813599782376,
            793.020962665022,
        ),
    )
    reduction = evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
        activity_prefactor=math.exp(-0.3),
        molecular_density=2.745984325468291,
        reduced_multiplier_lower=0.1747148367922813,
        reduced_multiplier_derivative_bounds=transported,
        principal_fourth_derivative_bound=898.320411591799,
        projector_mixed_derivative_bounds=(
            1.049423774084733,
            6.222073987836482,
            55.33637458882103,
            656.1829937778383,
        ),
        transverse_mixed_derivative_prefactors=prefactors,
        transverse_decay_rate=certificate.transverse_decay_rate,
        mixed_fourth_response_target=2701.73608171408,
    )
    nondecaying = float(
        reduction.principal_fourth_derivative_bound
        + reduction.projector_shape_fourth_bound
    )
    positive = bool(reduction.remaining_total_margin > 0.0)
    return Chapter6WLCDimensionFreeTransverseRow(
        analytic_fraction=analytic_fraction,
        projector_leakage_upper=certificate.projector_leakage_upper,
        transverse_decay_rate=certificate.transverse_decay_rate,
        transverse_derivative_prefactors=prefactors,
        transported_reduced_multiplier_bounds=transported,
        nondecaying_fourth_subtotal=nondecaying,
        remaining_transverse_allowance=(
            reduction.remaining_transverse_allowance
        ),
        transverse_fourth_charge=reduction.transverse_shape_fourth_bound,
        complete_independent_fourth_bound=reduction.total_fourth_bound,
        dimension_free_semigroup_bound_closed=certificate.closed,
        independent_transverse_budget_positive=positive,
        transverse_semigroup_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        proof_route="generic_absolute_bound_excluded",
        status="closed",
    )


def _failed_gate(row: Chapter6WLCDimensionFreeTransverseRow) -> str | None:
    finite_positive = (
        row.analytic_fraction,
        row.projector_leakage_upper,
        row.transverse_decay_rate,
        *row.transverse_derivative_prefactors,
        *row.transported_reduced_multiplier_bounds,
        row.nondecaying_fourth_subtotal,
        row.remaining_transverse_allowance,
        row.transverse_fourth_charge,
        row.complete_independent_fourth_bound,
    )
    if not all(
        math.isfinite(value) and value > 0.0
        for value in finite_positive
    ):
        return "finite"
    if not row.dimension_free_semigroup_bound_closed:
        return "semigroup_theorem"
    expected_positive = bool(
        row.transverse_fourth_charge < row.remaining_transverse_allowance
    )
    if (
        row.independent_transverse_budget_positive != expected_positive
        or row.independent_transverse_budget_positive
    ):
        return "budget_classification"
    if not (
        row.proof_route == "generic_absolute_bound_excluded"
        and row.status == "closed"
        and not row.transverse_semigroup_certified
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main() -> int:
    row = _evaluate_row()
    failure = _failed_gate(row)
    print(f"analytic_fraction={row.analytic_fraction:.15g}")
    print(
        "projector_leakage_upper="
        f"{row.projector_leakage_upper:.15g}"
    )
    print(
        "transverse_decay_rate="
        f"{row.transverse_decay_rate:.15g}"
    )
    print(
        "transverse_derivative_prefactors="
        + ",".join(
            f"{value:.15g}"
            for value in row.transverse_derivative_prefactors
        )
    )
    print(
        "remaining_transverse_allowance="
        f"{row.remaining_transverse_allowance:.15g}"
    )
    print(
        "transverse_fourth_charge="
        f"{row.transverse_fourth_charge:.15g}"
    )
    print(
        "independent_transverse_budget_positive="
        f"{int(row.independent_transverse_budget_positive)}"
    )
    print(f"proof_route={row.proof_route}")
    print(
        "transverse_semigroup_certified="
        f"{int(row.transverse_semigroup_certified)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print(
        "check=passed: dimension-free theorem closed; "
        "generic absolute budget excluded"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

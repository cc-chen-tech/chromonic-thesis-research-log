#!/usr/bin/env python3
"""Check one continuum-high insertion in the Chapter 6 projector channel."""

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

from chromonic.chapter6_interaction_tail import (
    chapter6_onsager_weighted_tail_bound,
)
from chromonic.chapter6_wlc_harmonic_localization import (
    evaluate_chapter6_harmonic_localized_projector_bound,
    evaluate_chapter6_harmonic_localized_principal_first_derivative,
    evaluate_chapter6_harmonic_localized_principal_higher_derivative,
    evaluate_chapter6_harmonic_localized_principal_second_derivative,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_wlc_high_resolvent_bound,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)


@dataclass(frozen=True)
class Chapter6WLCHarmonicLocalizationRow:
    low_maximum_degree: int
    high_minimum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    root_max_abs_residual: float
    continuum_tail_weight_upper: float
    continuum_high_embedding: float
    full_interaction_embedding: float
    localized_resolvent_pair_prefactor: float
    generic_resolvent_pair_prefactor: float
    localization_ratio: float
    principal_first_derivative_factor: float
    principal_first_derivative_bound: float
    principal_second_derivative_factor: float
    principal_second_derivative_bound: float
    principal_third_derivative_bound: float
    generic_principal_third_derivative_bound: float
    principal_fourth_derivative_bound: float
    generic_principal_fourth_derivative_bound: float
    localized_fourth_projector_bound: float
    generic_fourth_projector_bound: float
    authoritative_source_evaluated: bool
    harmonic_support_separated: bool
    high_resolvent_consumed: bool
    principal_third_channel_closed: bool
    principal_fourth_channel_closed: bool
    conditional_only: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCHarmonicLocalizationRow:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    density = float(state.target_molecular_density)
    excluded = float(
        center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
    )
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=int(state.basis.maximum_degree),
        field_coefficients=state.field_coefficients,
        molecular_density=density,
        angular_excluded_scale=excluded,
        persistence_length=state.propagator.persistence_length,
        lambda_effective=root.result.lambda_effective,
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
    high_resolvent = evaluate_chapter6_wlc_high_resolvent_bound(
        isolation,
        operator_ball_radius=operator_radius,
    )
    low = int(state.basis.maximum_degree)
    high_minimum = 2 * low + 2
    tail = chapter6_onsager_weighted_tail_bound(2 * low)
    continuum_embedding = math.sqrt(
        2.0
        * excluded
        * density
        * tail.recurrence_tail_upper_bound
    )
    result = evaluate_chapter6_harmonic_localized_projector_bound(
        high_resolvent,
        low_maximum_degree=low,
        high_minimum_degree=high_minimum,
        high_direction_norm=continuum_embedding,
        other_direction_norms=(full_embedding,) * 3,
    )
    principal_first = (
        evaluate_chapter6_harmonic_localized_principal_first_derivative(
            high_resolvent,
            low_maximum_degree=low,
            high_minimum_degree=high_minimum,
            high_direction_norm=continuum_embedding,
        )
    )
    principal_second = (
        evaluate_chapter6_harmonic_localized_principal_second_derivative(
            high_resolvent,
            low_maximum_degree=low,
            high_minimum_degree=high_minimum,
            high_direction_norm=continuum_embedding,
            other_direction_norm=full_embedding,
        )
    )
    principal_third = (
        evaluate_chapter6_harmonic_localized_principal_higher_derivative(
            high_resolvent,
            derivative_order=3,
            low_maximum_degree=low,
            high_minimum_degree=high_minimum,
            high_direction_norm=continuum_embedding,
            other_direction_norms=(full_embedding,) * 2,
        )
    )
    principal_fourth = (
        evaluate_chapter6_harmonic_localized_principal_higher_derivative(
            high_resolvent,
            derivative_order=4,
            low_maximum_degree=low,
            high_minimum_degree=high_minimum,
            high_direction_norm=continuum_embedding,
            other_direction_norms=(full_embedding,) * 3,
        )
    )
    return Chapter6WLCHarmonicLocalizationRow(
        low_maximum_degree=low,
        high_minimum_degree=high_minimum,
        molecular_density=density,
        angular_excluded_scale=excluded,
        root_max_abs_residual=float(root.result.max_abs_residual),
        continuum_tail_weight_upper=tail.recurrence_tail_upper_bound,
        continuum_high_embedding=continuum_embedding,
        full_interaction_embedding=full_embedding,
        localized_resolvent_pair_prefactor=(
            result.localized_resolvent_pair_prefactor
        ),
        generic_resolvent_pair_prefactor=(
            result.generic_resolvent_pair_prefactor
        ),
        localization_ratio=result.localization_ratio,
        principal_first_derivative_factor=(
            principal_first.localization_factor
        ),
        principal_first_derivative_bound=(
            principal_first.first_derivative_bound
        ),
        principal_second_derivative_factor=(
            2.0 * principal_second.localized_state_response_factor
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
        localized_fourth_projector_bound=(
            result.projector_derivative_bound
        ),
        generic_fourth_projector_bound=(
            result.generic_projector_derivative_bound
        ),
        authoritative_source_evaluated=True,
        harmonic_support_separated=result.harmonic_support_separated,
        high_resolvent_consumed=result.high_resolvent_consumed,
        principal_third_channel_closed=principal_third.closed,
        principal_fourth_channel_closed=principal_fourth.closed,
        conditional_only=result.conditional_only,
        fixed_mass_tensor_certified=result.fixed_mass_tensor_certified,
        continuum_source_enclosed=result.continuum_source_enclosed,
        continuum_coercivity=result.continuum_coercivity,
        status=(
            "closed"
            if (
                result.closed
                and principal_first.closed
                and principal_second.closed
                and principal_third.closed
                and principal_fourth.closed
            )
            else "open"
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCHarmonicLocalizationRow:
    return Chapter6WLCHarmonicLocalizationRow(
        low_maximum_degree=60,
        high_minimum_degree=122,
        molecular_density=2.74598432547,
        angular_excluded_scale=0.7,
        root_max_abs_residual=8.24788018354e-14,
        continuum_tail_weight_upper=0.00823076602088836,
        continuum_high_embedding=0.1778824788222795,
        full_interaction_embedding=2.0292267479275656,
        localized_resolvent_pair_prefactor=0.23210898859546725,
        generic_resolvent_pair_prefactor=18.331199990896945,
        localization_ratio=0.012661963685450478,
        principal_first_derivative_factor=0.012661712315876525,
        principal_first_derivative_bound=0.0022522967728827014,
        principal_second_derivative_factor=0.08106240740255452,
        principal_second_derivative_bound=0.029260601423537386,
        principal_third_derivative_bound=1.3601170207034983,
        generic_principal_third_derivative_bound=107.41754237270258,
        principal_fourth_derivative_bound=70.9011944863797,
        generic_principal_fourth_derivative_bound=5599.541765220062,
        localized_fourth_projector_bound=151.78155714507642,
        generic_fourth_projector_bound=11987.205216793072,
        authoritative_source_evaluated=False,
        harmonic_support_separated=True,
        high_resolvent_consumed=True,
        principal_third_channel_closed=True,
        principal_fourth_channel_closed=True,
        conditional_only=True,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCHarmonicLocalizationRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.molecular_density,
        row.angular_excluded_scale,
        row.root_max_abs_residual,
        row.continuum_tail_weight_upper,
        row.continuum_high_embedding,
        row.full_interaction_embedding,
        row.localized_resolvent_pair_prefactor,
        row.generic_resolvent_pair_prefactor,
        row.localization_ratio,
        row.principal_first_derivative_factor,
        row.principal_first_derivative_bound,
        row.principal_second_derivative_factor,
        row.principal_second_derivative_bound,
        row.principal_third_derivative_bound,
        row.generic_principal_third_derivative_bound,
        row.principal_fourth_derivative_bound,
        row.generic_principal_fourth_derivative_bound,
        row.localized_fourth_projector_bound,
        row.generic_fourth_projector_bound,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in scalars):
        return "finite"
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.low_maximum_degree == 60
        and row.high_minimum_degree == 122
        and row.high_minimum_degree > 2 * row.low_maximum_degree
        and row.root_max_abs_residual < 1e-10
    ):
        return "source"
    expected_embedding = math.sqrt(
        2.0
        * row.angular_excluded_scale
        * row.molecular_density
        * row.continuum_tail_weight_upper
    )
    if not (
        math.isclose(
            row.continuum_high_embedding,
            expected_embedding,
            rel_tol=2e-12,
        )
        and math.isclose(
            row.localization_ratio,
            row.localized_resolvent_pair_prefactor
            / row.generic_resolvent_pair_prefactor,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.principal_first_derivative_bound,
            row.principal_first_derivative_factor
            * row.continuum_high_embedding,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.principal_second_derivative_bound,
            row.principal_second_derivative_factor
            * row.continuum_high_embedding
            * row.full_interaction_embedding,
            rel_tol=2e-15,
        )
    ):
        return "identity"
    if not (
        row.harmonic_support_separated
        and row.high_resolvent_consumed
        and row.localization_ratio < 1.0
        and row.principal_first_derivative_factor < 1.0
        and row.principal_first_derivative_bound
        < row.continuum_high_embedding
        and row.principal_second_derivative_factor < 1.0
        and row.principal_third_derivative_bound
        < row.generic_principal_third_derivative_bound
        and row.principal_fourth_derivative_bound
        < row.generic_principal_fourth_derivative_bound
        and row.principal_third_channel_closed
        and row.principal_fourth_channel_closed
        and row.localized_fourth_projector_bound
        < row.generic_fourth_projector_bound
    ):
        return "localization"
    if not (
        row.conditional_only
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCHarmonicLocalizationRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(
        "continuum_high_embedding="
        f"{row.continuum_high_embedding:.12g}"
    )
    print(f"localization_ratio={row.localization_ratio:.12g}")
    print(
        "principal_first_derivative_factor="
        f"{row.principal_first_derivative_factor:.12g}"
    )
    print(
        "principal_first_derivative_bound="
        f"{row.principal_first_derivative_bound:.12g}"
    )
    print(
        "principal_second_derivative_factor="
        f"{row.principal_second_derivative_factor:.12g}"
    )
    print(
        "principal_second_derivative_bound="
        f"{row.principal_second_derivative_bound:.12g}"
    )
    print(
        "principal_third_derivative_bound="
        f"{row.principal_third_derivative_bound:.12g}"
    )
    print(
        "principal_fourth_derivative_bound="
        f"{row.principal_fourth_derivative_bound:.12g}"
    )
    print(
        "principal_third_channel_closed="
        f"{int(row.principal_third_channel_closed)}"
    )
    print(
        "principal_fourth_channel_closed="
        f"{int(row.principal_fourth_channel_closed)}"
    )
    print(
        "localized_fourth_projector_bound="
        f"{row.localized_fourth_projector_bound:.12g}"
    )
    print(
        "generic_fourth_projector_bound="
        f"{row.generic_fourth_projector_bound:.12g}"
    )
    print(
        "harmonic_support_separated="
        f"{int(row.harmonic_support_separated)}"
    )
    print(f"high_resolvent_consumed={int(row.high_resolvent_consumed)}")
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(
        "continuum_source_enclosed="
        f"{int(row.continuum_source_enclosed)}"
    )
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    if failed is not None:
        print(f"first_failed_gate={failed}")
        print("check=failed: harmonic localization did not close")
        return 1
    print("check=passed: continuum-high projector channel localized")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

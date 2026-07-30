#!/usr/bin/env python3
"""Certify the Chapter 5 P18+ principal/projector high-mode channels."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter6_interaction_tail import (
    chapter6_onsager_weighted_tail_bound,
    evaluate_chapter6_high_mode_generator_embedding,
)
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
    evaluate_chapter6_wlc_sharp_source_gap,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)

try:
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from run_chapter5_wlc_quartic_directions_l400 import (  # type: ignore[no-redef]
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )


LOW_MAXIMUM_DEGREE = 8
HIGH_MINIMUM_DEGREE = 18
SOURCE_MAXIMUM_DEGREE = 400
SHARP_TAIL_SPLIT_DEGREE = 400
NESTED_TAIL_SPLIT_DEGREE = 408
OPERATOR_BALL_RADIUS = 0.004000000265521232
FOURTH_RESPONSE_BUDGET = 42744.4924770529


@dataclass(frozen=True)
class Chapter5WLCSharpHighResolventRow:
    source_maximum_degree: int
    low_maximum_degree: int
    high_minimum_degree: int
    old_source_gap_lower: float
    sharp_source_gap_lower: float
    uniform_ball_gap_lower: float
    high_interaction_embedding: float
    full_interaction_embedding: float
    high_row_resolvent_upper: float
    high_projector_row_upper: float
    principal_first_upper: float
    principal_second_upper: float
    principal_third_upper: float
    principal_fourth_upper: float
    projector_fourth_upper: float
    fourth_response_budget: float
    authoritative_source_evaluated: bool
    sharp_gap_certified: bool
    sharp_gap_consumed: bool
    nested_high_resolvent_certified: bool
    harmonic_selection_rule_closed: bool
    principal_projector_channels_certified: bool
    finite_middle_modes_certified: bool
    transverse_fixed_mass_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_row() -> Chapter5WLCSharpHighResolventRow:
    return Chapter5WLCSharpHighResolventRow(
        source_maximum_degree=400,
        low_maximum_degree=8,
        high_minimum_degree=18,
        old_source_gap_lower=0.5463536458012316,
        sharp_source_gap_lower=1.1347484137735908,
        uniform_ball_gap_lower=1.126748413242548,
        high_interaction_embedding=0.5202653107688694,
        full_interaction_embedding=1.927625579144212,
        high_row_resolvent_upper=0.45078401860061135,
        high_projector_row_upper=0.25396008883666904,
        principal_first_upper=0.28914451598445096,
        principal_second_upper=1.3265991849062735,
        principal_third_upper=27.891893043682014,
        principal_fourth_upper=572.6047715695229,
        projector_fourth_upper=508.19221473024766,
        fourth_response_budget=FOURTH_RESPONSE_BUDGET,
        authoritative_source_evaluated=False,
        sharp_gap_certified=True,
        sharp_gap_consumed=True,
        nested_high_resolvent_certified=True,
        harmonic_selection_rule_closed=True,
        principal_projector_channels_certified=True,
        finite_middle_modes_certified=False,
        transverse_fixed_mass_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter5_wlc_p18_high_principal_projector_certified",
    )


def _full_embedding(molecular_density: float) -> float:
    tail = chapter6_onsager_weighted_tail_bound(
        2,
        terminal_degree=4096,
    )
    p2_weight = float(
        5.0 * -chapter6_onsager_even_eigenvalue_closed_form(2)
    )
    return math.nextafter(
        math.sqrt(
            math.nextafter(2.0 * molecular_density, math.inf)
            * math.nextafter(
                p2_weight + tail.recurrence_tail_upper_bound,
                math.inf,
            )
        ),
        math.inf,
    )


def _full_row() -> Chapter5WLCSharpHighResolventRow:
    source = _load_source_cache(DEFAULT_SOURCE_CACHE)
    field = -np.asarray(source.generator[0, 1:], dtype=float)
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=SOURCE_MAXIMUM_DEGREE,
        field_coefficients=field,
        molecular_density=source.molecular_density,
        angular_excluded_scale=1.0,
        persistence_length=10.0,
        lambda_effective=source.lambda_effective,
        summation_terminal_degree=4096,
    )
    sharp = evaluate_chapter6_wlc_sharp_source_gap(
        isolation,
        field_coefficients=field,
        tail_split_degree=SHARP_TAIL_SPLIT_DEGREE,
        operator_ball_radius=OPERATOR_BALL_RADIUS,
        precision_bits=128,
    )
    nested = evaluate_chapter6_wlc_nested_high_resolvent_bound(
        isolation,
        low_maximum_degree=LOW_MAXIMUM_DEGREE,
        field_coefficients=field,
        tail_split_degree=NESTED_TAIL_SPLIT_DEGREE,
        operator_ball_radius=OPERATOR_BALL_RADIUS,
        finite_high_spectral_method="gershgorin",
        sharp_source_gap=sharp,
    )
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=source.molecular_density,
        angular_excluded_scale=1.0,
        low_maximum_degree=HIGH_MINIMUM_DEGREE - 2,
        finite_maximum_degree=SOURCE_MAXIMUM_DEGREE,
        terminal_degree=4096,
    )
    high_embedding = float(high.total_embedding_upper)
    full_embedding = _full_embedding(source.molecular_density)
    principal_first = (
        evaluate_chapter6_harmonic_localized_principal_first_derivative(
            nested,
            low_maximum_degree=LOW_MAXIMUM_DEGREE,
            high_minimum_degree=HIGH_MINIMUM_DEGREE,
            high_direction_norm=high_embedding,
        )
    )
    principal_second = (
        evaluate_chapter6_harmonic_localized_principal_second_derivative(
            nested,
            low_maximum_degree=LOW_MAXIMUM_DEGREE,
            high_minimum_degree=HIGH_MINIMUM_DEGREE,
            high_direction_norm=high_embedding,
            other_direction_norm=full_embedding,
        )
    )
    principal_third = (
        evaluate_chapter6_harmonic_localized_principal_higher_derivative(
            nested,
            derivative_order=3,
            low_maximum_degree=LOW_MAXIMUM_DEGREE,
            high_minimum_degree=HIGH_MINIMUM_DEGREE,
            high_direction_norm=high_embedding,
            other_direction_norms=(full_embedding, full_embedding),
        )
    )
    principal_fourth = (
        evaluate_chapter6_harmonic_localized_principal_higher_derivative(
            nested,
            derivative_order=4,
            low_maximum_degree=LOW_MAXIMUM_DEGREE,
            high_minimum_degree=HIGH_MINIMUM_DEGREE,
            high_direction_norm=high_embedding,
            other_direction_norms=(full_embedding,) * 3,
        )
    )
    projector_fourth = evaluate_chapter6_harmonic_localized_projector_bound(
        nested,
        low_maximum_degree=LOW_MAXIMUM_DEGREE,
        high_minimum_degree=HIGH_MINIMUM_DEGREE,
        high_direction_norm=high_embedding,
        other_direction_norms=(full_embedding,) * 3,
    )
    channels = bool(
        principal_first.closed
        and principal_second.closed
        and principal_third.closed
        and principal_fourth.closed
        and projector_fourth.closed
        and principal_fourth.principal_derivative_bound
        < FOURTH_RESPONSE_BUDGET
        and projector_fourth.projector_derivative_bound
        < FOURTH_RESPONSE_BUDGET
    )
    return Chapter5WLCSharpHighResolventRow(
        source_maximum_degree=SOURCE_MAXIMUM_DEGREE,
        low_maximum_degree=LOW_MAXIMUM_DEGREE,
        high_minimum_degree=HIGH_MINIMUM_DEGREE,
        old_source_gap_lower=(
            isolation.conditional_exact_gap_lower_bound
        ),
        sharp_source_gap_lower=sharp.exact_source_gap_lower_bound,
        uniform_ball_gap_lower=sharp.uniform_ball_gap_lower_bound,
        high_interaction_embedding=high_embedding,
        full_interaction_embedding=full_embedding,
        high_row_resolvent_upper=nested.high_row_resolvent_norm_upper,
        high_projector_row_upper=nested.high_projector_row_norm_upper,
        principal_first_upper=principal_first.first_derivative_bound,
        principal_second_upper=principal_second.second_derivative_bound,
        principal_third_upper=principal_third.principal_derivative_bound,
        principal_fourth_upper=principal_fourth.principal_derivative_bound,
        projector_fourth_upper=projector_fourth.projector_derivative_bound,
        fourth_response_budget=FOURTH_RESPONSE_BUDGET,
        authoritative_source_evaluated=True,
        sharp_gap_certified=sharp.closed,
        sharp_gap_consumed=nested.sharp_source_gap_consumed,
        nested_high_resolvent_certified=nested.closed,
        harmonic_selection_rule_closed=bool(
            HIGH_MINIMUM_DEGREE > 2 * LOW_MAXIMUM_DEGREE
        ),
        principal_projector_channels_certified=channels,
        finite_middle_modes_certified=False,
        transverse_fixed_mass_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_p18_high_principal_projector_certified"
            if channels
            else "chapter5_wlc_p18_high_principal_projector_open"
        ),
    )


def failed_gate(
    row: Chapter5WLCSharpHighResolventRow,
    *,
    expected_authoritative: bool,
) -> str | None:
    values = (
        row.old_source_gap_lower,
        row.sharp_source_gap_lower,
        row.uniform_ball_gap_lower,
        row.high_interaction_embedding,
        row.full_interaction_embedding,
        row.high_row_resolvent_upper,
        row.high_projector_row_upper,
        row.principal_first_upper,
        row.principal_second_upper,
        row.principal_third_upper,
        row.principal_fourth_upper,
        row.projector_fourth_upper,
        row.fourth_response_budget,
    )
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        return "finite"
    if row.authoritative_source_evaluated != expected_authoritative:
        return "source"
    if not (
        row.source_maximum_degree == 400
        and row.low_maximum_degree == 8
        and row.high_minimum_degree == 18
        and row.high_minimum_degree > 2 * row.low_maximum_degree
        and row.sharp_source_gap_lower > row.old_source_gap_lower
        and row.uniform_ball_gap_lower > 0.0
    ):
        return "geometry"
    if not (
        row.sharp_gap_certified
        and row.sharp_gap_consumed
        and row.nested_high_resolvent_certified
        and row.harmonic_selection_rule_closed
        and row.principal_projector_channels_certified
        and row.principal_fourth_upper < row.fourth_response_budget
        and row.projector_fourth_upper < row.fourth_response_budget
    ):
        return "principal_projector"
    if (
        row.finite_middle_modes_certified
        or row.transverse_fixed_mass_certified
        or row.continuum_source_enclosed
        or row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "chapter5_wlc_p18_high_principal_projector_certified":
        return "status"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    row = _full_row() if arguments.mode == "full" else _smoke_row()
    print(f"old_source_gap_lower={row.old_source_gap_lower:.15g}")
    print(f"sharp_source_gap_lower={row.sharp_source_gap_lower:.15g}")
    print(f"uniform_ball_gap_lower={row.uniform_ball_gap_lower:.15g}")
    print(
        "high_interaction_embedding="
        f"{row.high_interaction_embedding:.15g}"
    )
    print(
        "high_row_resolvent_upper="
        f"{row.high_row_resolvent_upper:.15g}"
    )
    print(
        "high_projector_row_upper="
        f"{row.high_projector_row_upper:.15g}"
    )
    print(f"principal_first_upper={row.principal_first_upper:.15g}")
    print(f"principal_second_upper={row.principal_second_upper:.15g}")
    print(f"principal_third_upper={row.principal_third_upper:.15g}")
    print(f"principal_fourth_upper={row.principal_fourth_upper:.15g}")
    print(f"projector_fourth_upper={row.projector_fourth_upper:.15g}")
    print(
        "principal_projector_channels_certified="
        f"{str(row.principal_projector_channels_certified).lower()}"
    )
    print(
        "finite_middle_modes_certified="
        f"{str(row.finite_middle_modes_certified).lower()}"
    )
    print(
        "transverse_fixed_mass_certified="
        f"{str(row.transverse_fixed_mass_certified).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(row.continuum_source_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(row.continuum_coercivity).lower()}")
    failure = failed_gate(
        row,
        expected_authoritative=arguments.mode == "full",
    )
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print(
        "check=passed: P18+ principal/projector high channels certified; "
        "transverse and P10-P16 remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

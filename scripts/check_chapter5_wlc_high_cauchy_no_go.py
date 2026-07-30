#!/usr/bin/env python3
"""Exclude analytic-radius tuning of the current Chapter 5 high-mode route."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math

import numpy as np

from chromonic.chapter5_wlc_arb_low_ball import (
    evaluate_chapter5_wlc_hessian_fourth_ceiling,
)
from chromonic.chapter5_wlc_high_cauchy_no_go import (
    Chapter5WLCDimensionFreeCauchyNoGo,
    evaluate_chapter5_wlc_dimension_free_cauchy_no_go,
)
from chromonic.chapter6_interaction_tail import (
    chapter6_onsager_weighted_tail_bound,
    evaluate_chapter6_high_mode_generator_embedding,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)

try:
    from scripts.check_chapter5_wlc_arb_low_ball import (
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_arb_low_ball import (  # type: ignore[no-redef]
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )


MOLECULAR_DENSITY = 2.365513476625477
SOURCE_REDUCED_MULTIPLIER = 0.3700150329317
HIGH_INTERACTION_EMBEDDING = 0.707159195857702
FULL_INTERACTION_EMBEDDING = 1.927625579144212
SOURCE_ANGULAR_GAP = 1.1583667178734804
FOURTH_RESPONSE_BUDGET = 42744.4924770385
PHYSICAL_ENERGY_RADIUS = 0.0020750919207541707
LOW_RESPONSE_VARIATION_BUDGET = 0.0964917743151
CENTER_CUBIC_FROBENIUS_UPPER = 2.15062450208


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _baseline_result() -> Chapter5WLCDimensionFreeCauchyNoGo:
    return evaluate_chapter5_wlc_dimension_free_cauchy_no_go(
        activity_prefactor=1.0,
        molecular_density=MOLECULAR_DENSITY,
        reduced_multiplier_lower=SOURCE_REDUCED_MULTIPLIER,
        high_interaction_embedding=HIGH_INTERACTION_EMBEDDING,
        full_interaction_embedding=FULL_INTERACTION_EMBEDDING,
        maximum_admissible_angular_gap=SOURCE_ANGULAR_GAP,
        fourth_response_budget=FOURTH_RESPONSE_BUDGET,
    )


def _authoritative_result() -> Chapter5WLCDimensionFreeCauchyNoGo:
    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        exact_infinite_length=True
    )
    eigenvalues = np.linalg.eigvalsh(np.asarray(context.generator, dtype=float))
    source_gap = float(eigenvalues[-1] - eigenvalues[-2])
    reduced = float(context.source_lambda - eigenvalues[-1])
    density = float(context.target_molecular_density)
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=density,
        angular_excluded_scale=1.0,
        low_maximum_degree=8,
        finite_maximum_degree=400,
        terminal_degree=4096,
    )
    tail = chapter6_onsager_weighted_tail_bound(2, terminal_degree=4096)
    p2_weight = float(
        5.0 * -chapter6_onsager_even_eigenvalue_closed_form(2)
    )
    full = math.nextafter(
        math.sqrt(
            math.nextafter(2.0 * density, math.inf)
            * math.nextafter(
                p2_weight + tail.recurrence_tail_upper_bound,
                math.inf,
            )
        ),
        math.inf,
    )
    target = evaluate_chapter5_wlc_hessian_fourth_ceiling(
        physical_energy_radius=PHYSICAL_ENERGY_RADIUS,
        low_response_variation_budget=LOW_RESPONSE_VARIATION_BUDGET,
        center_cubic_frobenius_upper=CENTER_CUBIC_FROBENIUS_UPPER,
    )
    return evaluate_chapter5_wlc_dimension_free_cauchy_no_go(
        activity_prefactor=float(context.activity_prefactor),
        molecular_density=density,
        reduced_multiplier_lower=reduced,
        high_interaction_embedding=high.total_embedding_upper,
        full_interaction_embedding=full,
        maximum_admissible_angular_gap=source_gap,
        fourth_response_budget=target.maximum_uniform_fourth_response,
    )


def failed_gate(row: Chapter5WLCDimensionFreeCauchyNoGo) -> str | None:
    scalars = (
        row.cauchy_factor_lower,
        row.optimistic_transverse_decay_upper,
        row.optimistic_geometric_ratio_lower,
        row.optimistic_zeroth_moment_lower,
        row.transverse_fourth_lower,
        row.fourth_response_budget,
        row.minimum_budget_excess,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if not all(value > 0.0 for value in scalars[:-1]):
        return "positive"
    if not (
        row.analytic_minimization_closed
        and row.optimistic_decay_reduction_closed
    ):
        return "derivation"
    if not row.proof_route_excluded:
        return "route_not_excluded"
    if not row.closed:
        return "closure"
    if (
        row.high_sector_certified
        or row.continuum_source_enclosed
        or row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    row = (
        _authoritative_result()
        if arguments.mode == "full"
        else _baseline_result()
    )
    print(f"source_reduced_multiplier={row.reduced_multiplier_lower:.15g}")
    print(
        "maximum_admissible_angular_gap="
        f"{row.maximum_admissible_angular_gap:.15g}"
    )
    print(
        "high_interaction_embedding="
        f"{row.high_interaction_embedding:.15g}"
    )
    print(
        "full_interaction_embedding="
        f"{row.full_interaction_embedding:.15g}"
    )
    print(f"cauchy_factor_lower={row.cauchy_factor_lower:.15g}")
    print(
        "transverse_fourth_lower="
        f"{row.transverse_fourth_lower:.15g}"
    )
    print(
        "fourth_response_budget="
        f"{row.fourth_response_budget:.15g}"
    )
    print(f"minimum_budget_excess={row.minimum_budget_excess:.15g}")
    print(f"proof_route_excluded={str(row.proof_route_excluded).lower()}")
    print(f"high_sector_certified={str(row.high_sector_certified).lower()}")
    print(
        "continuum_source_enclosed="
        f"{str(row.continuum_source_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(row.continuum_coercivity).lower()}")
    failure = failed_gate(row)
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print(
        "check=passed: current embedding-plus-Cauchy high-mode route excluded"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

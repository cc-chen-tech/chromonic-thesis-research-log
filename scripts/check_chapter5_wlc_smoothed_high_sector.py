#!/usr/bin/env python3
"""Check the conditional WLC-smoothed high-angular-sector theorem.

The reported value ``C_WLC=380.798709`` is the finite ``L=40`` center
diagnostic, not a continuum enclosure. It is not marked as a certified
ordered-phase response constant, so the production verdict remains open even
when the conditional numerical inequality is small.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

from chromonic.chapter5_wlc_smoothed_high_sector import (
    Chapter5WLCSmoothedHighSectorCertificate,
    evaluate_chapter5_wlc_finite_response_sobolev_diagnostic,
    evaluate_chapter5_wlc_smoothed_high_sector,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)

try:
    from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
except ModuleNotFoundError:
    from check_chapter5_wlc_source_sobolev import _solve_refined_root


MOLECULAR_DENSITY = 2.365513476625477
ANGULAR_EXCLUDED_SCALE = 1.0
DIAGNOSTIC_RESPONSE_SOBOLEV_BOUND = 380.798709
PRODUCTION_HIGH_BLOCK_THRESHOLD = 0.1
RETAINED_CUTOFFS = (2, 4, 6, 8, 12, 20, 40, 60, 80, 100)


@dataclass(frozen=True)
class Chapter5WLCSmoothedHighSectorBundle:
    rows: tuple[Chapter5WLCSmoothedHighSectorCertificate, ...]
    diagnostic_response_sobolev_bound: float
    finite_diagnostic_evaluated: bool
    finite_diagnostic_closed: bool
    theorem_closed: bool
    response_sobolev_certified: bool
    conditional_lowest_cutoff: int | None
    production_lowest_cutoff: int | None
    production_gate_passed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_finite_diagnostic() -> float:
    seed = _solve_refined_root(12, None).result.nematic
    phase = _solve_refined_root(
        40,
        seed.result.state.field_coefficients,
    ).result.nematic
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        phase,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
    )
    diagnostic = evaluate_chapter5_wlc_finite_response_sobolev_diagnostic(
        block
    )
    if not diagnostic.finite_diagnostic_closed:
        raise RuntimeError("finite L40 response Sobolev diagnostic did not close")
    return float(diagnostic.finite_upper_bound)


def evaluate_bundle(
    *,
    diagnostic_bound: float = DIAGNOSTIC_RESPONSE_SOBOLEV_BOUND,
    finite_diagnostic_evaluated: bool = False,
) -> Chapter5WLCSmoothedHighSectorBundle:
    rows = tuple(
        evaluate_chapter5_wlc_smoothed_high_sector(
            retained_maximum_degree=cutoff,
            molecular_density=MOLECULAR_DENSITY,
            angular_excluded_scale=ANGULAR_EXCLUDED_SCALE,
            response_sobolev_bound=diagnostic_bound,
            response_sobolev_certified=False,
            contraction_threshold=PRODUCTION_HIGH_BLOCK_THRESHOLD,
        )
        for cutoff in RETAINED_CUTOFFS
    )
    theorem_closed = bool(
        len(rows) == len(RETAINED_CUTOFFS)
        and all(row.onsager_recurrence_monotone for row in rows)
        and all(
            rows[index].interaction_hminus1_ratio
            > rows[index + 1].interaction_hminus1_ratio
            for index in range(len(rows) - 1)
        )
    )
    conditional = next(
        (
            row.retained_maximum_degree
            for row in rows
            if row.numerical_gate_passed
        ),
        None,
    )
    certified = bool(all(row.sobolev_response_certified for row in rows))
    production = next(
        (
            row.retained_maximum_degree
            for row in rows
            if row.production_gate_passed
        ),
        None,
    )
    production_passed = bool(
        theorem_closed and certified and production is not None
    )
    return Chapter5WLCSmoothedHighSectorBundle(
        rows=rows,
        diagnostic_response_sobolev_bound=float(diagnostic_bound),
        finite_diagnostic_evaluated=bool(finite_diagnostic_evaluated),
        finite_diagnostic_closed=True,
        theorem_closed=theorem_closed,
        response_sobolev_certified=certified,
        conditional_lowest_cutoff=conditional,
        production_lowest_cutoff=production,
        production_gate_passed=production_passed,
        status=(
            "chapter5_wlc_smoothed_high_sector_production_closed"
            if production_passed
            else "chapter5_wlc_smoothed_high_sector_theorem_closed_response_open"
        ),
    )


def failed_gate(bundle: Chapter5WLCSmoothedHighSectorBundle) -> str | None:
    if not bundle.finite_diagnostic_closed:
        return "finite_diagnostic"
    if not bundle.theorem_closed:
        return "theorem"
    if tuple(row.retained_maximum_degree for row in bundle.rows) != RETAINED_CUTOFFS:
        return "cutoffs"
    if bundle.conditional_lowest_cutoff != 6:
        return "conditional_scan"
    if (
        bundle.response_sobolev_certified
        or bundle.production_lowest_cutoff is not None
        or bundle.production_gate_passed
    ):
        return "claim_boundary"
    if bundle.status != (
        "chapter5_wlc_smoothed_high_sector_theorem_closed_response_open"
    ):
        return "status"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    if arguments.mode == "full":
        diagnostic_bound = _evaluate_full_finite_diagnostic()
        bundle = evaluate_bundle(
            diagnostic_bound=diagnostic_bound,
            finite_diagnostic_evaluated=True,
        )
    else:
        bundle = evaluate_bundle()
    for row in bundle.rows:
        print(
            f"L={row.retained_maximum_degree} "
            f"first_high={row.first_high_degree} "
            f"hminus1_ratio={row.interaction_hminus1_ratio:.12g} "
            f"diagnostic_bound={row.smoothed_high_sector_bound:.12g} "
            f"maximum_C_WLC={row.maximum_admissible_response_sobolev_bound:.12g}"
        )
    print("rate=inverse_fifth")
    print(f"production_high_block_threshold={PRODUCTION_HIGH_BLOCK_THRESHOLD}")
    print(
        "finite_diagnostic_evaluated="
        + str(bundle.finite_diagnostic_evaluated).lower()
    )
    print(
        "diagnostic_C_WLC="
        f"{bundle.diagnostic_response_sobolev_bound:.12g}"
    )
    print(
        "conditional_lowest_cutoff="
        + (
            str(bundle.conditional_lowest_cutoff)
            if bundle.conditional_lowest_cutoff is not None
            else "OPEN"
        )
    )
    print(
        "response_sobolev_certified="
        + str(bundle.response_sobolev_certified).lower()
    )
    print(
        "production_lowest_cutoff="
        + (
            str(bundle.production_lowest_cutoff)
            if bundle.production_lowest_cutoff is not None
            else "OPEN"
        )
    )
    print(
        "production_gate_passed="
        + str(bundle.production_gate_passed).lower()
    )
    failure = failed_gate(bundle)
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print(
        "check=passed: WLC-smoothed high-sector theorem closed; "
        "ordered response constant open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

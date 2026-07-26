#!/usr/bin/env python3
"""Exclude every analytic radius in the complete P18+ Cauchy route."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from chromonic.chapter5_wlc_full_cauchy_no_go import (
    Chapter5WLCFullCauchyNoGo,
    evaluate_chapter5_wlc_full_cauchy_no_go,
)

try:
    from scripts.check_chapter5_wlc_sharp_high_resolvent import _full_row
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_sharp_high_resolvent import (  # type: ignore[no-redef]
        _full_row,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (  # type: ignore[no-redef]
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )


PARTITION_COUNT = 256
ANALYTIC_FRACTION_COVER_UPPER = 0.216


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_result() -> Chapter5WLCFullCauchyNoGo:
    return evaluate_chapter5_wlc_full_cauchy_no_go(
        activity_prefactor=1.0,
        molecular_density=2.365513476625477,
        reduced_multiplier_lower=0.3700150329317,
        reduced_multiplier_derivative_bounds=(0.0, 0.0, 0.0),
        high_interaction_embedding=0.5202653107688694,
        full_interaction_embedding=1.927625579144212,
        uniform_spectral_gap_lower=1.126748413242548,
        fourth_response_budget=42744.4924770529,
        partition_count=PARTITION_COUNT,
        analytic_fraction_cover_upper=ANALYTIC_FRACTION_COVER_UPPER,
    )


def _authoritative_result() -> Chapter5WLCFullCauchyNoGo:
    sharp = _full_row()
    source = _load_source_cache(DEFAULT_SOURCE_CACHE)
    top = float(np.linalg.eigvalsh(np.asarray(source.generator, dtype=float))[-1])
    reduced = float(source.lambda_effective - top)
    return evaluate_chapter5_wlc_full_cauchy_no_go(
        activity_prefactor=1.0,
        molecular_density=source.molecular_density,
        reduced_multiplier_lower=reduced,
        # Zero is deliberately optimistic.  The fourth transverse endpoint
        # alone already excludes this Cauchy architecture.
        reduced_multiplier_derivative_bounds=(0.0, 0.0, 0.0),
        high_interaction_embedding=sharp.high_interaction_embedding,
        full_interaction_embedding=sharp.full_interaction_embedding,
        uniform_spectral_gap_lower=sharp.uniform_ball_gap_lower,
        fourth_response_budget=sharp.fourth_response_budget,
        partition_count=PARTITION_COUNT,
        analytic_fraction_cover_upper=ANALYTIC_FRACTION_COVER_UPPER,
    )


def failed_gate(row: Chapter5WLCFullCauchyNoGo) -> str | None:
    if not row.positive_decay_domain_covered:
        return "domain_cover"
    if not row.interval_monotonicity_closed:
        return "monotonicity"
    if not row.directed_rounding_closed:
        return "directed_rounding"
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
        else _smoke_result()
    )
    print(
        "analytic_fraction_cover_upper="
        f"{row.analytic_fraction_cover_upper:.15g}"
    )
    print(f"partition_count={row.partition_count}")
    print(
        "minimizing_interval="
        f"[{row.minimizing_interval_lower:.15g},"
        f"{row.minimizing_interval_upper:.15g}]"
    )
    print(
        "transverse_fourth_uniform_lower="
        f"{row.transverse_fourth_uniform_lower:.15g}"
    )
    print(f"fourth_response_budget={row.fourth_response_budget:.15g}")
    print(f"minimum_budget_excess={row.minimum_budget_excess:.15g}")
    print("multiplier_derivative_charges_used=false")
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
        "check=passed: complete P18+ Cauchy radius family excluded; "
        "physical high sector remains open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

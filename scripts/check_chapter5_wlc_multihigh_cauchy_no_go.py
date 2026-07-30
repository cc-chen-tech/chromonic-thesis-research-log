#!/usr/bin/env python3
"""Audit the Chapter 5 normalized multihigh Cauchy proof family."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_multihigh_cauchy_no_go import (
    Chapter5WLCMultiHighCauchyNoGo,
    evaluate_chapter5_wlc_multihigh_cauchy_no_go,
)
from chromonic.chapter6_interaction_tail import (
    evaluate_chapter6_high_mode_generator_embedding,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)

try:
    from scripts.check_chapter5_wlc_sharp_high_resolvent import (
        _full_row as _sharp_full_row,
    )
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_sharp_high_resolvent import (  # type: ignore[no-redef]
        _full_row as _sharp_full_row,
    )
    from run_chapter5_wlc_quartic_directions_l400 import (  # type: ignore[no-redef]
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
    )


PARTITION_COUNT = 256
ANALYTIC_FRACTION_COVER_UPPER = 0.216
FOURTH_RESPONSE_BUDGET = 42744.4924770529


@dataclass(frozen=True)
class Chapter5WLCMultiHighCauchyNoGoRow:
    high_generator_square_sum_upper: float
    sectors: tuple[Chapter5WLCMultiHighCauchyNoGo, ...]
    two_high_route_excluded: bool
    three_high_route_excluded: bool
    four_high_route_excluded: bool
    multihigh_sector_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate(
    *,
    density: float,
    reduced_multiplier: float,
    full_embedding: float,
    uniform_gap: float,
) -> Chapter5WLCMultiHighCauchyNoGoRow:
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=density,
        angular_excluded_scale=1.0,
        low_maximum_degree=14,
        finite_maximum_degree=400,
        terminal_degree=4096,
    )
    square_sum = high.total_embedding_squared_upper
    targets = tuple(
        evaluate_chapter6_multihigh_normalized_target(
            high_multiplicity=multiplicity,
            high_generator_square_sum_upper=square_sum,
            mixed_fourth_target=FOURTH_RESPONSE_BUDGET,
            onsager_high_square_tail_enclosed=high.decomposition_closed,
        )
        for multiplicity in (2, 3, 4)
    )
    sectors = tuple(
        evaluate_chapter5_wlc_multihigh_cauchy_no_go(
            high_multiplicity=target.high_multiplicity,
            activity_prefactor=1.0,
            molecular_density=density,
            reduced_multiplier_lower=reduced_multiplier,
            full_interaction_embedding=full_embedding,
            uniform_spectral_gap_lower=uniform_gap,
            maximum_normalized_response_constant=(
                target.maximum_normalized_response_constant
            ),
            partition_count=PARTITION_COUNT,
            analytic_fraction_cover_upper=ANALYTIC_FRACTION_COVER_UPPER,
        )
        for target in targets
    )
    pattern = tuple(sector.proof_route_excluded for sector in sectors)
    return Chapter5WLCMultiHighCauchyNoGoRow(
        high_generator_square_sum_upper=square_sum,
        sectors=sectors,
        two_high_route_excluded=pattern[0],
        three_high_route_excluded=pattern[1],
        four_high_route_excluded=pattern[2],
        multihigh_sector_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_multihigh_cauchy_pattern_certified"
            if pattern == (True, True, False)
            else "chapter5_wlc_multihigh_cauchy_pattern_open"
        ),
    )


def _smoke_row() -> Chapter5WLCMultiHighCauchyNoGoRow:
    return _evaluate(
        density=2.365513476625477,
        reduced_multiplier=0.3700150329317,
        full_embedding=1.927625579144212,
        uniform_gap=1.126748413242548,
    )


def _full_row() -> Chapter5WLCMultiHighCauchyNoGoRow:
    sharp = _sharp_full_row()
    source = _load_source_cache(DEFAULT_SOURCE_CACHE)
    top = float(np.linalg.eigvalsh(np.asarray(source.generator, dtype=float))[-1])
    return _evaluate(
        density=source.molecular_density,
        reduced_multiplier=float(source.lambda_effective - top),
        full_embedding=sharp.full_interaction_embedding,
        uniform_gap=sharp.uniform_ball_gap_lower,
    )

def failed_gate(row: Chapter5WLCMultiHighCauchyNoGoRow) -> str | None:
    if len(row.sectors) != 3:
        return "sector_count"
    if not all(
        sector.positive_decay_domain_covered
        and sector.interval_monotonicity_closed
        and sector.directed_rounding_closed
        for sector in row.sectors
    ):
        return "interval_certificate"
    if not (
        row.two_high_route_excluded
        and row.three_high_route_excluded
        and not row.four_high_route_excluded
    ):
        return "expected_pattern"
    if row.status != "chapter5_wlc_multihigh_cauchy_pattern_certified":
        return "status"
    if (
        row.multihigh_sector_certified
        or row.continuum_source_enclosed
        or row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    row = _full_row() if arguments.mode == "full" else _smoke_row()
    print(
        "high_generator_square_sum_upper="
        f"{row.high_generator_square_sum_upper:.15g}"
    )
    for sector in row.sectors:
        prefix = f"k{sector.high_multiplicity}"
        print(
            f"{prefix}_normalized_target="
            f"{sector.maximum_normalized_response_constant:.15g}"
        )
        print(
            f"{prefix}_uniform_lower="
            f"{sector.normalized_fourth_uniform_lower:.15g}"
        )
        print(
            f"{prefix}_target_ratio={sector.minimum_target_ratio:.15g}"
        )
        print(
            f"{prefix}_route_excluded="
            f"{str(sector.proof_route_excluded).lower()}"
        )
    print(
        "multihigh_sector_certified="
        f"{str(row.multihigh_sector_certified).lower()}"
    )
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
        "check=passed: generic Cauchy routes excluded for k=2,3; "
        "k=4 remains open and no physical multihigh sector is certified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Print exact Chapter 5 response targets for every P12+ high sector."""

from __future__ import annotations

from chromonic.chapter5_wlc_high_tail_targets import (
    evaluate_chapter5_wlc_high_tail_targets,
)

try:
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_arb_p2_l400 import (  # type: ignore[no-redef]
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )


MOLECULAR_DENSITY = 2.365513476625477
MINIMUM_HIGH_DEGREE = 12


def main() -> int:
    coefficient_budget = LOW_VARIATION_TRIAL / WORKING_ENERGY_RADIUS
    result = evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=MOLECULAR_DENSITY,
        minimum_high_degree=MINIMUM_HIGH_DEGREE,
        low_variation_coefficient_budget=coefficient_budget,
    )
    print(f"molecular_density={result.molecular_density:.15g}")
    print(f"minimum_high_degree={result.minimum_high_degree}")
    print(
        "low_variation_coefficient_budget="
        f"{result.low_variation_coefficient_budget:.15g}"
    )
    print(
        "high_generator_square_sum_upper="
        f"{result.high_generator_square_sum_upper:.15g}"
    )
    for target in result.targets:
        print(
            f"multiplicity={target.high_multiplicity} "
            f"slot_count={target.symmetric_slot_count} "
            "sector_factor_upper="
            f"{target.normalized_sector_factor_upper:.15g} "
            "maximum_normalized_response_constant="
            f"{target.maximum_normalized_response_constant:.15g}"
        )
    print(
        "onsager_high_square_tail_enclosed="
        f"{str(result.onsager_high_square_tail_enclosed).lower()}"
    )
    print(
        "one_high_sector_certified=" f"{str(result.one_high_sector_certified).lower()}"
    )
    print(
        "multihigh_sectors_certified="
        f"{str(result.multihigh_sectors_certified).lower()}"
    )
    if (
        not result.closed
        or result.one_high_sector_certified
        or result.multihigh_sectors_certified
        or result.finite_low_ball_certified
        or result.continuum_source_enclosed
    ):
        print("check=failed: high-tail target reduction claim boundary")
        return 1
    print("check=passed: exact P12+ targets closed; response comparisons open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

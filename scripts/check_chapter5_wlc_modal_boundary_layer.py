#!/usr/bin/env python3
"""Check axisymmetric WLC heat-kernel squared-L2 coverage of fixed degrees.

The prescribed degrees are the final points from the independently generated
exact-infinite continuation schedule in
``tests/test_chapter5_wlc_infinite_fractionation.py::infinite_rigid_refinement``.
This analytic checker does not fit any cutoff-law parameter to those degrees
and does not claim full-S2 convergence.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from chromonic.chapter5_wlc_modal_boundary_layer import (
    compare_chapter5_wlc_modal_schedule,
    evaluate_chapter5_wlc_modal_degree_scaling,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)


SQUARED_L2_FRACTION_TOLERANCE = 1e-6
FINAL_MODAL_SCHEDULE = tuple(
    (persistence_length, degrees[-1])
    for persistence_length, degrees in CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
)


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _run_smoke(squared_l2_fraction_tolerance: float) -> int:
    scaling = evaluate_chapter5_wlc_modal_degree_scaling(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=100.0,
        squared_l2_fraction_tolerance=squared_l2_fraction_tolerance,
    )
    print(
        "mode=smoke squared_l2_fraction_tolerance="
        f"{squared_l2_fraction_tolerance:.0e}"
    )
    print(f"smoke_required_degree={scaling.required_degree:d}")
    print("full_schedule=SKIPPED/NOT RUN")
    print("check=passed: smoke validation only")
    return 0


def _run_full(
    schedule: Sequence[tuple[float, int]],
    squared_l2_fraction_tolerance: float,
    summation_absolute_tolerance: float,
    maximum_terms: int,
    maximum_degree: int,
) -> int:
    comparison = compare_chapter5_wlc_modal_schedule(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        schedule=schedule,
        squared_l2_fraction_tolerance=squared_l2_fraction_tolerance,
        summation_absolute_tolerance=summation_absolute_tolerance,
        maximum_terms=maximum_terms,
        maximum_degree=maximum_degree,
    )
    print(
        "mode=full squared_l2_fraction_tolerance="
        f"{squared_l2_fraction_tolerance:.0e}"
    )
    print(
        "lp required_degree prescribed_degree safety_ratio "
        "achieved_certified_upper_squared_l2_fraction "
        "achieved_log_certified_upper_squared_l2_fraction status"
    )
    for point in comparison.points:
        print(
            f"{point.persistence_length:.12g} "
            f"{point.required_degree:d} "
            f"{point.prescribed_degree:d} "
            f"{point.safety_ratio:.12g} "
            f"{point.achieved_certified_upper_relative_omitted_squared_l2_fraction:.12g} "
            f"{point.achieved_log_certified_upper_relative_omitted_squared_l2_fraction:.12g} "
            f"{point.status}"
        )
    uncovered = [
        f"{point.persistence_length:.12g}"
        for point in comparison.points
        if point.status == "uncovered"
    ]
    unresolved = [
        f"{point.persistence_length:.12g}"
        for point in comparison.points
        if point.status == "unresolved"
    ]
    if uncovered or unresolved:
        details = []
        if uncovered:
            details.append(f"uncovered={','.join(uncovered)}")
        if unresolved:
            details.append(f"unresolved={','.join(unresolved)}")
        print(f"check=failed: {' '.join(details)}")
        return 1
    print("check=passed: full squared_l2_fraction schedule covered")
    return 0


def main(
    argv: Sequence[str] | None = None,
    schedule: Sequence[tuple[float, int]] = FINAL_MODAL_SCHEDULE,
    *,
    squared_l2_fraction_tolerance: float = SQUARED_L2_FRACTION_TOLERANCE,
    summation_absolute_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
    maximum_degree: int = 100_000,
) -> int:
    """Run one default or injected schedule check and return its exit status."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke(squared_l2_fraction_tolerance)
    return _run_full(
        schedule,
        squared_l2_fraction_tolerance,
        summation_absolute_tolerance,
        maximum_terms,
        maximum_degree,
    )


if __name__ == "__main__":
    raise SystemExit(main())

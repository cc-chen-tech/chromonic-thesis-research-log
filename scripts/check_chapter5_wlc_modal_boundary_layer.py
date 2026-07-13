#!/usr/bin/env python3
"""Check axisymmetric WLC heat-kernel coverage of fixed continuation degrees.

The prescribed degrees are the final points from the independently generated
exact-infinite continuation schedule.  This analytic checker does not fit any
cutoff-law parameter to those degrees and does not claim full-S2 convergence.
"""

from __future__ import annotations

import argparse

from chromonic.chapter5_wlc_modal_boundary_layer import (
    compare_chapter5_wlc_modal_schedule,
    evaluate_chapter5_wlc_modal_degree_scaling,
)


EPSILON = 1e-6
FINAL_MODAL_SCHEDULE = (
    (10.0, 20),
    (20.0, 24),
    (30.0, 28),
    (50.0, 40),
    (70.0, 42),
    (100.0, 44),
    (150.0, 56),
    (200.0, 58),
    (300.0, 62),
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args()


def _run_smoke() -> None:
    scaling = evaluate_chapter5_wlc_modal_degree_scaling(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=100.0,
        relative_tolerance=EPSILON,
    )
    print(f"mode=smoke epsilon={EPSILON:.0e}")
    print(f"smoke_required_degree={scaling.required_degree:d}")
    print("full_schedule=SKIPPED/NOT RUN")
    print("check=passed: smoke validation only")


def _run_full() -> None:
    comparison = compare_chapter5_wlc_modal_schedule(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        schedule=FINAL_MODAL_SCHEDULE,
        relative_tolerance=EPSILON,
    )
    print(f"mode=full epsilon={EPSILON:.0e}")
    print("lp required prescribed safety achieved_tail achieved_log_tail status")
    for point in comparison.points:
        print(
            f"{point.persistence_length:.12g} "
            f"{point.required_degree:d} "
            f"{point.prescribed_degree:d} "
            f"{point.safety_ratio:.12g} "
            f"{point.achieved_certified_relative_omitted_norm:.12g} "
            f"{point.achieved_log_certified_relative_omitted_norm:.12g} "
            f"{point.status}"
        )
    uncovered = [
        f"{point.persistence_length:.12g}"
        for point in comparison.points
        if not point.covered
    ]
    nonconverged = [
        f"{point.persistence_length:.12g}"
        for point in comparison.points
        if not point.achieved_tail.converged
    ]
    if uncovered or nonconverged:
        details = []
        if uncovered:
            details.append(f"uncovered={','.join(uncovered)}")
        if nonconverged:
            details.append(f"nonconverged={','.join(nonconverged)}")
        raise SystemExit(f"check=failed: {' '.join(details)}")
    print("check=passed: full schedule covered")


def main() -> None:
    arguments = _arguments()
    if arguments.mode == "smoke":
        _run_smoke()
        return
    _run_full()


if __name__ == "__main__":
    main()

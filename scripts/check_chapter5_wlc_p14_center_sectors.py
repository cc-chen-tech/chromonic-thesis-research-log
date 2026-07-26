#!/usr/bin/env python3
"""Check the exact-in-length Chapter 5 repeated-P14 center sectors."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math

from chromonic.chapter5_wlc_one_high_reconstruction import (
    bound_chapter5_wlc_one_high_cubic_sector_frobenius,
)

try:
    from scripts import run_chapter5_wlc_multihigh_directions_l400 as runner
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import run_chapter5_wlc_multihigh_directions_l400 as runner


HIGH_DEGREE = 14


@dataclass(frozen=True)
class Chapter5WLCP14CenterSectorRow:
    high_degree: int
    one_high_frobenius_upper: float
    multihigh_frobenius_upper: tuple[float, float, float]
    normalized_constants: tuple[float, float, float]
    normalized_targets: tuple[float, float, float]
    one_high_checkpoint_complete: bool
    multihigh_checkpoint_complete: bool
    every_direction_jet_closed: bool
    exact_infinite_length_multihigh: bool
    every_repeated_degree_target_met: bool
    center_repeated_degree_sectors_certified: bool
    uniform_all_degree_comparison: bool
    distinct_high_degrees_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


Chapter5WLCRepeatedCenterSectorRow = Chapter5WLCP14CenterSectorRow


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_row() -> Chapter5WLCP14CenterSectorRow:
    return Chapter5WLCP14CenterSectorRow(
        high_degree=HIGH_DEGREE,
        one_high_frobenius_upper=0.00695408455778,
        multihigh_frobenius_upper=(
            0.000840882112809,
            4.76705739795e-05,
            1.65464440903e-06,
        ),
        normalized_constants=(
            0.00755083268535,
            0.00245880123404,
            0.000800525908533,
        ),
        normalized_targets=(
            46.0138848889,
            87.7385228093,
            273.197110009,
        ),
        one_high_checkpoint_complete=True,
        multihigh_checkpoint_complete=True,
        every_direction_jet_closed=True,
        exact_infinite_length_multihigh=True,
        every_repeated_degree_target_met=True,
        center_repeated_degree_sectors_certified=True,
        uniform_all_degree_comparison=False,
        distinct_high_degrees_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter5_wlc_p14_center_sectors_certified",
    )


def _full_row(
    high_degree: int = HIGH_DEGREE,
) -> Chapter5WLCP14CenterSectorRow:
    source = runner._load_source_cache(runner.DEFAULT_SOURCE_CACHE)
    high_gaunt = runner.even_legendre_gaunt_slice(
        maximum_degree=runner.MAXIMUM_DEGREE,
        direction_degree=high_degree,
        quadrature_points=runner.GAUNT_QUADRATURE_POINTS,
    )
    high_weight = float(
        -2.0
        * source.molecular_density
        * runner.onsager_legendre_eigenvalue(high_degree)
    )
    low, one_high = runner._known_tensor_enclosures(
        source=source,
        high_gaunt=high_gaunt,
        high_weight=high_weight,
        high_degree=high_degree,
        exact_infinite_length=True,
    )
    design = runner.chapter5_wlc_multihigh_direction_design()
    state = runner.load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=runner._checkpoint_for_high_degree(
            high_degree,
            exact_infinite_length=True,
        ),
        source_signature=runner._multihigh_source_signature(
            source,
            high_gaunt,
            high_weight,
            high_degree=high_degree,
            exact_infinite_length=True,
        ),
        directions=design.directions,
        require_complete=True,
    )
    intervals = tuple(
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    )
    enclosure = runner.reconstruct_chapter5_wlc_multihigh_coefficient_intervals(
        low,
        one_high,
        intervals,
    )
    bound = runner.bound_chapter5_wlc_multihigh_sector_frobenius(enclosure)
    square_weight = math.nextafter(
        high_weight * (2 * high_degree + 1),
        0.0,
    )
    normalized_map = runner._repeated_degree_normalized_constants(
        bound,
        high_generator_square_weight=square_weight,
    )
    variation_target = runner.evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=runner.WORKING_ENERGY_RADIUS,
        low_response_variation_budget=runner.LOW_VARIATION_TRIAL,
    )
    normalized_targets = runner.evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=source.molecular_density,
        minimum_high_degree=12,
        low_variation_coefficient_budget=(
            variation_target.maximum_uniform_fourth_response
        ),
    )
    one_high_sector = (
        bound_chapter5_wlc_one_high_cubic_sector_frobenius(one_high)
    )
    frobenius = tuple(
        float(bound.sector_frobenius_upper[power])
        for power in (2, 3, 4)
    )
    normalized = tuple(normalized_map[power] for power in (2, 3, 4))
    targets = tuple(
        normalized_targets.targets[power - 1].maximum_normalized_response_constant
        for power in (2, 3, 4)
    )
    jets = bool(
        state.complete
        and all(
            result is not None and result.jet_closed for result in state.results
        )
    )
    met = bool(all(value < target for value, target in zip(normalized, targets)))
    certified = bool(
        jets
        and enclosure.coefficient_intervals_closed
        and bound.directed_rounding_closed
        and one_high_sector.directed_rounding_closed
        and met
    )
    return Chapter5WLCP14CenterSectorRow(
        high_degree=high_degree,
        one_high_frobenius_upper=(
            one_high_sector.one_high_sector_frobenius_upper
        ),
        multihigh_frobenius_upper=frobenius,  # type: ignore[arg-type]
        normalized_constants=normalized,  # type: ignore[arg-type]
        normalized_targets=targets,  # type: ignore[arg-type]
        one_high_checkpoint_complete=True,
        multihigh_checkpoint_complete=state.complete,
        every_direction_jet_closed=jets,
        exact_infinite_length_multihigh=True,
        every_repeated_degree_target_met=met,
        center_repeated_degree_sectors_certified=certified,
        uniform_all_degree_comparison=False,
        distinct_high_degrees_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            f"chapter5_wlc_p{high_degree}_center_sectors_certified"
            if certified
            else f"chapter5_wlc_p{high_degree}_center_sectors_open"
        ),
    )


def failed_gate(
    row: Chapter5WLCP14CenterSectorRow,
    expected_degree: int = HIGH_DEGREE,
) -> str | None:
    values = (
        row.one_high_frobenius_upper,
        *row.multihigh_frobenius_upper,
        *row.normalized_constants,
        *row.normalized_targets,
    )
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        return "finite_positive"
    if not (
        row.high_degree == expected_degree
        and row.one_high_checkpoint_complete
        and row.multihigh_checkpoint_complete
        and row.every_direction_jet_closed
        and row.exact_infinite_length_multihigh
        and row.every_repeated_degree_target_met
        and row.center_repeated_degree_sectors_certified
    ):
        return "production_certificate"
    if not all(
        value < target
        for value, target in zip(
            row.normalized_constants,
            row.normalized_targets,
        )
    ):
        return "normalized_targets"
    if (
        row.uniform_all_degree_comparison
        or row.distinct_high_degrees_enclosed
        or row.full_p2468_ball_enclosed
        or row.continuum_source_enclosed
        or row.continuum_coercivity
    ):
        return "claim_boundary"
    expected_status = (
        f"chapter5_wlc_p{expected_degree}_center_sectors_certified"
    )
    if row.status != expected_status:
        return "status"
    return None


def run_center_sector_check(
    argv: Sequence[str] | None,
    *,
    high_degree: int,
    smoke_row: Chapter5WLCP14CenterSectorRow,
) -> int:
    arguments = _arguments(argv)
    row = (
        _full_row(high_degree)
        if arguments.mode == "full"
        else smoke_row
    )
    print(f"high_degree={row.high_degree}")
    print(f"one_high_frobenius_upper={row.one_high_frobenius_upper:.15g}")
    for index, power in enumerate((2, 3, 4)):
        print(
            f"exactly_{power}_high_frobenius_upper="
            f"{row.multihigh_frobenius_upper[index]:.15g}"
        )
        print(
            f"repeated_degree_C{power}="
            f"{row.normalized_constants[index]:.15g}"
        )
        print(
            f"repeated_degree_C{power}_target="
            f"{row.normalized_targets[index]:.15g}"
        )
    print(
        "center_repeated_degree_sectors_certified="
        f"{str(row.center_repeated_degree_sectors_certified).lower()}"
    )
    print(
        "uniform_all_degree_comparison="
        f"{str(row.uniform_all_degree_comparison).lower()}"
    )
    print(
        "distinct_high_degrees_enclosed="
        f"{str(row.distinct_high_degrees_enclosed).lower()}"
    )
    print(
        "full_p2468_ball_enclosed="
        f"{str(row.full_p2468_ball_enclosed).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(row.continuum_source_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(row.continuum_coercivity).lower()}")
    failure = failed_gate(row, expected_degree=high_degree)
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print(
        "check=passed: exact-in-length repeated-"
        f"P{high_degree} center sectors certified"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_center_sector_check(
        argv,
        high_degree=HIGH_DEGREE,
        smoke_row=_smoke_row(),
    )


if __name__ == "__main__":
    raise SystemExit(main())

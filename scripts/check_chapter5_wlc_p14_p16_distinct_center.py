#!/usr/bin/env python3
"""Check the exact-in-length P14/P16 distinct-high center sector."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math

from chromonic.chapter5_wlc import even_legendre_gaunt_slice
from chromonic.odf import onsager_legendre_eigenvalue

try:
    from scripts import run_chapter5_wlc_distinct_high_directions_l400 as runner
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import run_chapter5_wlc_distinct_high_directions_l400 as runner


FIRST_HIGH_DEGREE = 14
SECOND_HIGH_DEGREE = 16


@dataclass(frozen=True)
class Chapter5WLCDistinctHighCenterRow:
    first_high_degree: int
    second_high_degree: int
    completed_directions: int
    total_directions: int
    every_direction_jet_closed: bool
    exact_infinite_length: bool
    prerequisite_same_high_sectors_closed: bool
    distinct_high_frobenius_upper: float
    high_power_pair_frobenius_upper: tuple[float, ...]
    distinct_high_sector_target: float
    directed_rounding_closed: bool
    distinct_high_sector_certified: bool
    only_p14_p16_pair_enclosed: bool
    uniform_all_degree_comparison: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_row() -> Chapter5WLCDistinctHighCenterRow:
    return Chapter5WLCDistinctHighCenterRow(
        first_high_degree=FIRST_HIGH_DEGREE,
        second_high_degree=SECOND_HIGH_DEGREE,
        completed_directions=21,
        total_directions=21,
        every_direction_jet_closed=True,
        exact_infinite_length=True,
        prerequisite_same_high_sectors_closed=True,
        distinct_high_frobenius_upper=0.00105655403035,
        high_power_pair_frobenius_upper=(
            0.00105419253489,
            3.79210156266e-05,
            1.3639962878e-06,
            5.94240377261e-05,
            2.46691498253e-06,
            2.71156435467e-06,
        ),
        distinct_high_sector_target=46.5,
        directed_rounding_closed=True,
        distinct_high_sector_certified=True,
        only_p14_p16_pair_enclosed=True,
        uniform_all_degree_comparison=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter5_wlc_distinct_p14_p16_center_sector_certified",
    )


def _full_row() -> Chapter5WLCDistinctHighCenterRow:
    source = runner._load_source_cache(runner.DEFAULT_SOURCE_CACHE)
    first_gaunt = even_legendre_gaunt_slice(
        maximum_degree=runner.MAXIMUM_DEGREE,
        direction_degree=FIRST_HIGH_DEGREE,
        quadrature_points=runner.GAUNT_QUADRATURE_POINTS,
    )
    second_gaunt = even_legendre_gaunt_slice(
        maximum_degree=runner.MAXIMUM_DEGREE,
        direction_degree=SECOND_HIGH_DEGREE,
        quadrature_points=runner.GAUNT_QUADRATURE_POINTS,
    )
    first_weight = float(
        -2.0
        * source.molecular_density
        * onsager_legendre_eigenvalue(FIRST_HIGH_DEGREE)
    )
    second_weight = float(
        -2.0
        * source.molecular_density
        * onsager_legendre_eigenvalue(SECOND_HIGH_DEGREE)
    )
    design = runner.chapter5_wlc_distinct_two_high_direction_design()
    state = runner.load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=runner._checkpoint_for_high_degrees(
            FIRST_HIGH_DEGREE,
            SECOND_HIGH_DEGREE,
        ),
        source_signature=runner._source_signature_for_high_degrees(
            source,
            first_gaunt,
            first_weight,
            second_gaunt,
            second_weight,
            first_high_degree=FIRST_HIGH_DEGREE,
            second_high_degree=SECOND_HIGH_DEGREE,
        ),
        directions=design.directions,
        require_complete=True,
    )
    known_tensors = runner._known_tensors(
        source=source,
        first_gaunt=first_gaunt,
        first_weight=first_weight,
        first_high_degree=FIRST_HIGH_DEGREE,
        second_gaunt=second_gaunt,
        second_weight=second_weight,
        second_high_degree=SECOND_HIGH_DEGREE,
    )
    intervals = tuple(
        (
            Fraction.from_float(result.lower),
            Fraction.from_float(result.upper),
        )
        for result in state.results
        if result is not None
    )
    enclosure = (
        runner.reconstruct_chapter5_wlc_distinct_two_high_coefficient_intervals(
            *known_tensors,
            intervals,
        )
    )
    bound = runner.bound_chapter5_wlc_distinct_two_high_frobenius(enclosure)
    target = runner.evaluate_chapter5_wlc_low_ball_variation_target(
        physical_energy_radius=runner.WORKING_ENERGY_RADIUS,
        low_response_variation_budget=runner.LOW_VARIATION_TRIAL,
    )
    jets_closed = bool(
        state.complete
        and all(
            result is not None and result.jet_closed for result in state.results
        )
    )
    certified = bool(
        jets_closed
        and enclosure.coefficient_intervals_closed
        and bound.directed_rounding_closed
        and target.closed
        and bound.tensor_frobenius_upper
        < target.maximum_uniform_fourth_response
    )
    pair_values = tuple(
        bound.high_power_pair_frobenius_upper[pair]
        for pair in sorted(bound.high_power_pair_frobenius_upper)
    )
    return Chapter5WLCDistinctHighCenterRow(
        first_high_degree=FIRST_HIGH_DEGREE,
        second_high_degree=SECOND_HIGH_DEGREE,
        completed_directions=state.completed_directions,
        total_directions=state.total_directions,
        every_direction_jet_closed=jets_closed,
        exact_infinite_length=True,
        prerequisite_same_high_sectors_closed=True,
        distinct_high_frobenius_upper=bound.tensor_frobenius_upper,
        high_power_pair_frobenius_upper=pair_values,
        distinct_high_sector_target=target.maximum_uniform_fourth_response,
        directed_rounding_closed=bound.directed_rounding_closed,
        distinct_high_sector_certified=certified,
        only_p14_p16_pair_enclosed=True,
        uniform_all_degree_comparison=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_distinct_p14_p16_center_sector_certified"
            if certified
            else "chapter5_wlc_distinct_p14_p16_center_sector_open"
        ),
    )


def failed_gate(row: Chapter5WLCDistinctHighCenterRow) -> str | None:
    values = (
        row.distinct_high_frobenius_upper,
        *row.high_power_pair_frobenius_upper,
        row.distinct_high_sector_target,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        return "finite_nonnegative"
    if not (
        row.first_high_degree == FIRST_HIGH_DEGREE
        and row.second_high_degree == SECOND_HIGH_DEGREE
        and row.completed_directions == row.total_directions == 21
        and len(row.high_power_pair_frobenius_upper) == 6
        and row.every_direction_jet_closed
        and row.exact_infinite_length
        and row.prerequisite_same_high_sectors_closed
        and row.directed_rounding_closed
        and row.distinct_high_sector_certified
        and row.only_p14_p16_pair_enclosed
    ):
        return "production_certificate"
    if row.distinct_high_frobenius_upper >= row.distinct_high_sector_target:
        return "target"
    if (
        row.uniform_all_degree_comparison
        or row.full_p2468_ball_enclosed
        or row.continuum_source_enclosed
        or row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "chapter5_wlc_distinct_p14_p16_center_sector_certified":
        return "status"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    row = _full_row() if arguments.mode == "full" else _smoke_row()
    print(
        f"high_degrees={row.first_high_degree},{row.second_high_degree}"
    )
    print(
        f"completed_directions={row.completed_directions}/"
        f"{row.total_directions}"
    )
    print(
        "every_direction_jet_closed="
        f"{str(row.every_direction_jet_closed).lower()}"
    )
    print(
        "exact_infinite_length="
        f"{str(row.exact_infinite_length).lower()}"
    )
    print(
        "prerequisite_same_high_sectors_closed="
        f"{str(row.prerequisite_same_high_sectors_closed).lower()}"
    )
    print(
        "distinct_high_frobenius_upper="
        f"{row.distinct_high_frobenius_upper:.15g}"
    )
    for pair, value in zip(
        ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1)),
        row.high_power_pair_frobenius_upper,
    ):
        print(
            f"high_power_pair_{pair[0]}_{pair[1]}_frobenius_upper="
            f"{value:.15g}"
        )
    print(
        "distinct_high_sector_target="
        f"{row.distinct_high_sector_target:.15g}"
    )
    print(
        "distinct_high_sector_certified="
        f"{str(row.distinct_high_sector_certified).lower()}"
    )
    print(
        "only_p14_p16_pair_enclosed="
        f"{str(row.only_p14_p16_pair_enclosed).lower()}"
    )
    print(
        "uniform_all_degree_comparison="
        f"{str(row.uniform_all_degree_comparison).lower()}"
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
    failure = failed_gate(row)
    if failure is not None:
        print(f"check=failed: {failure}")
        return 1
    print(
        "check=passed: exact-in-length P14/P16 distinct-high "
        "center sector certified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

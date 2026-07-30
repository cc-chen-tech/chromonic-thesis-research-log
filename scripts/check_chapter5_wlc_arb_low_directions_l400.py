#!/usr/bin/env python3
"""Certify selected L400 low-mode diagonal fourth-response targets.

The sampled pure and mixed directions are rigorous one-dimensional Arb
certificates.  They do not constitute a uniform bound on the retained low
unit sphere, so every continuum-promotion flag remains fail closed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
except ModuleNotFoundError:
    from check_chapter5_wlc_source_sobolev import _solve_refined_root

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_center_fourth_response,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)

try:
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        BARTA_GRID_POINTS,
        DIAGONAL_FOURTH_TARGET,
        LENGTH_CUTOFF,
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_p2_l400 import (
        BARTA_GRID_POINTS,
        DIAGONAL_FOURTH_TARGET,
        LENGTH_CUTOFF,
        LOW_VARIATION_TRIAL,
        MAXIMUM_DEGREE,
        PRECISION_BITS,
        WORKING_ENERGY_RADIUS,
    )


DIRECTION_LABELS = ("P2", "P4", "P6", "P8", "MIXED_TOP4")
MIXED_TOP4_RAW = np.asarray(
    (-0.87658944, -0.44112142, -0.18165257, -0.06078632),
    dtype=float,
)
MIXED_TOP4_COEFFICIENTS = MIXED_TOP4_RAW / np.linalg.norm(MIXED_TOP4_RAW)
POLARIZATION_CONSTANT = 4.0**4 / math.factorial(4)


@dataclass(frozen=True)
class Chapter5WLCArbLowDirectionRow:
    label: str
    normalized_fourth_lower: float
    normalized_fourth_upper: float
    diagonal_fourth_upper_bound: float
    variation_charge: float
    remaining_trial_allowance: float
    jet_closed: bool
    diagonal_target_positive: bool


@dataclass(frozen=True)
class Chapter5WLCArbLowDirectionsL400Bundle:
    maximum_degree: int
    length_cutoff: int
    precision_bits: int
    root_max_abs_residual: float
    rows: tuple[Chapter5WLCArbLowDirectionRow, ...]
    authoritative_source_evaluated: bool
    all_sampled_directions_positive: bool
    full_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _assemble_row(
    label: str,
    lower: float,
    upper: float,
    *,
    jet_closed: bool,
) -> Chapter5WLCArbLowDirectionRow:
    diagonal_upper = float(max(abs(lower), abs(upper)))
    charge = float(
        POLARIZATION_CONSTANT * diagonal_upper * WORKING_ENERGY_RADIUS
    )
    remaining = float(LOW_VARIATION_TRIAL - charge)
    positive = bool(
        jet_closed
        and diagonal_upper < DIAGONAL_FOURTH_TARGET
        and remaining > 0.0
    )
    return Chapter5WLCArbLowDirectionRow(
        label=label,
        normalized_fourth_lower=float(lower),
        normalized_fourth_upper=float(upper),
        diagonal_fourth_upper_bound=diagonal_upper,
        variation_charge=charge,
        remaining_trial_allowance=remaining,
        jet_closed=bool(jet_closed),
        diagonal_target_positive=positive,
    )


def _assemble_bundle(
    rows: tuple[Chapter5WLCArbLowDirectionRow, ...],
    *,
    root_max_abs_residual: float,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCArbLowDirectionsL400Bundle:
    sampled_positive = bool(
        tuple(row.label for row in rows) == DIRECTION_LABELS
        and all(row.diagonal_target_positive for row in rows)
    )
    return Chapter5WLCArbLowDirectionsL400Bundle(
        maximum_degree=MAXIMUM_DEGREE,
        length_cutoff=LENGTH_CUTOFF,
        precision_bits=PRECISION_BITS,
        root_max_abs_residual=float(root_max_abs_residual),
        rows=rows,
        authoritative_source_evaluated=bool(authoritative_source_evaluated),
        all_sampled_directions_positive=sampled_positive,
        full_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "l400_sampled_low_directions_closed_uniform_low_sphere_open"
            if sampled_positive
            else "l400_sampled_low_directions_open"
        ),
    )


def _evaluate_smoke_bundle() -> Chapter5WLCArbLowDirectionsL400Bundle:
    values = (
        ("P2", 0.5276960339397192, 2.7770587895065546),
        ("P4", -0.08481214032508433, 0.0022583145182579756),
        ("P6", -0.009657030561356805, 0.0019453138374956325),
        ("P8", -0.001981440038434812, 0.0022058612212276785),
        ("MIXED_TOP4", -0.6817273497581482, 2.461449146270752),
    )
    rows = tuple(
        _assemble_row(label, lower, upper, jet_closed=True)
        for label, lower, upper in values
    )
    return _assemble_bundle(
        rows,
        root_max_abs_residual=3.1785379733695114e-12,
        authoritative_source_evaluated=False,
    )


def _authoritative_source():
    field = None
    coexistence = None
    for degree in (12, 40, 80, 120, 160, 200, 240, 300, 400):
        coexistence = _solve_refined_root(degree, field)
        field = np.asarray(
            coexistence.result.nematic.result.state.field_coefficients,
            dtype=float,
        )
    if coexistence is None:
        raise RuntimeError("L400 source continuation schedule is empty")
    return coexistence.result.nematic


def _evaluate_full_bundle() -> Chapter5WLCArbLowDirectionsL400Bundle:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    phase = _authoritative_source()
    state = phase.result.state
    occupation = evaluate_chapter6_continuum_occupation_bound(
        phase,
        field_error_bound=0.0,
        angular_excluded_scale=1.0,
        barta_grid_points=BARTA_GRID_POINTS,
    )
    density = float(state.target_molecular_density)
    weights = np.asarray(
        [
            -2.0 * density * state.basis.onsager_eigenvalues[index]
            for index in range(1, 5)
        ],
        dtype=float,
    )
    directions: list[tuple[str, np.ndarray, float]] = [
        (
            f"P{2 * index}",
            np.asarray(state.basis.gaunt_tensors[index], dtype=float),
            float(weights[index - 1]),
        )
        for index in range(1, 5)
    ]
    mixed_gaunt = sum(
        MIXED_TOP4_COEFFICIENTS[index]
        * math.sqrt(weights[index])
        * state.basis.gaunt_tensors[index + 1]
        for index in range(4)
    )
    directions.append(("MIXED_TOP4", np.asarray(mixed_gaunt), 1.0))

    rows = []
    for label, gaunt, weight in directions:
        jet = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=state.propagator.generator,
            p2_gaunt_matrix=gaunt,
            interaction_weight=weight,
            lambda_effective=phase.result.lambda_effective,
            activity_prefactor=1.0,
            target_molecular_density=density,
            spectral_gap_lower=occupation.spectral_decay_rate,
            length_cutoff=LENGTH_CUTOFF,
            precision_bits=PRECISION_BITS,
        )
        response = evaluate_chapter6_arb_p2_center_fourth_response(
            jet,
            working_energy_radius=WORKING_ENERGY_RADIUS,
            outward_tensor_variation_allowance=LOW_VARIATION_TRIAL,
        )
        rows.append(
            _assemble_row(
                label,
                float(response.normalized_fourth_derivative_ball.lower()),
                float(response.normalized_fourth_derivative_ball.upper()),
                jet_closed=bool(jet.closed and response.closed),
            )
        )
    return _assemble_bundle(
        tuple(rows),
        root_max_abs_residual=float(phase.result.max_abs_residual),
        authoritative_source_evaluated=True,
    )


def _failed_gate(
    bundle: Chapter5WLCArbLowDirectionsL400Bundle,
    *,
    expected_full: bool,
) -> str | None:
    if tuple(row.label for row in bundle.rows) != DIRECTION_LABELS:
        return "directions"
    if not (
        bundle.maximum_degree == MAXIMUM_DEGREE
        and bundle.length_cutoff == LENGTH_CUTOFF
        and bundle.precision_bits == PRECISION_BITS
        and math.isfinite(bundle.root_max_abs_residual)
        and 0.0 <= bundle.root_max_abs_residual < 1e-8
    ):
        return "source"
    for row in bundle.rows:
        values = (
            row.normalized_fourth_lower,
            row.normalized_fourth_upper,
            row.diagonal_fourth_upper_bound,
            row.variation_charge,
            row.remaining_trial_allowance,
        )
        if not all(math.isfinite(value) for value in values):
            return "finite"
        expected_charge = (
            POLARIZATION_CONSTANT
            * row.diagonal_fourth_upper_bound
            * WORKING_ENERGY_RADIUS
        )
        expected_positive = bool(
            row.jet_closed
            and row.diagonal_fourth_upper_bound < DIAGONAL_FOURTH_TARGET
            and row.remaining_trial_allowance > 0.0
        )
        if not (
            row.normalized_fourth_upper >= row.normalized_fourth_lower
            and math.isclose(
                row.diagonal_fourth_upper_bound,
                max(
                    abs(row.normalized_fourth_lower),
                    abs(row.normalized_fourth_upper),
                ),
                rel_tol=0.0,
                abs_tol=0.0,
            )
            and math.isclose(
                row.variation_charge,
                expected_charge,
                rel_tol=2e-13,
                abs_tol=2e-15,
            )
            and math.isclose(
                row.remaining_trial_allowance,
                LOW_VARIATION_TRIAL - row.variation_charge,
                rel_tol=2e-13,
                abs_tol=2e-15,
            )
            and row.diagonal_target_positive == expected_positive
            and expected_positive
        ):
            return f"direction_{row.label}"
    if bundle.authoritative_source_evaluated != expected_full:
        return "authority"
    if not bundle.all_sampled_directions_positive:
        return "sampled_directions"
    if not (
        not bundle.full_low_tensor_certified
        and not bundle.continuum_source_enclosed
        and not bundle.continuum_coercivity
        and bundle.status
        == "l400_sampled_low_directions_closed_uniform_low_sphere_open"
    ):
        return "claim_boundary"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    bundle = (
        _evaluate_full_bundle()
        if arguments.mode == "full"
        else _evaluate_smoke_bundle()
    )
    failed = _failed_gate(bundle, expected_full=arguments.mode == "full")
    print(f"maximum_degree={bundle.maximum_degree}")
    print(f"length_cutoff={bundle.length_cutoff}")
    for row in bundle.rows:
        print(
            f"direction={row.label} "
            f"lower={row.normalized_fourth_lower:.12g} "
            f"upper={row.normalized_fourth_upper:.12g} "
            f"absolute_upper={row.diagonal_fourth_upper_bound:.12g} "
            f"charge={row.variation_charge:.12g} "
            f"remaining={row.remaining_trial_allowance:.12g}"
        )
    print(
        "all_sampled_directions_positive="
        f"{str(bundle.all_sampled_directions_positive).lower()}"
    )
    print(
        "full_low_tensor_certified="
        f"{str(bundle.full_low_tensor_certified).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(bundle.continuum_source_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(bundle.continuum_coercivity).lower()}")
    if failed is not None:
        raise RuntimeError(f"L400 low-direction checker failed at {failed}")
    print("check=passed: sampled L400 low directions closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

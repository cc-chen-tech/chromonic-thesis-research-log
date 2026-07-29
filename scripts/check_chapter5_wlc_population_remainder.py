#!/usr/bin/env python3
"""Validate the finite-modal WLC population remainder at rigid endpoints."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    continue_chapter5_wlc_infinite_rigid_refinement,
)
from chromonic.chapter5_wlc_population_remainder import (
    chapter5_wlc_population_kernel_r01,
    chapter5_wlc_population_kernel_r11,
    derive_chapter5_wlc_population_kernel_conditional_law,
    evaluate_chapter5_wlc_population_kernel_effective_powers,
    evaluate_chapter5_wlc_population_remainder,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)


@dataclass(frozen=True)
class _Endpoint:
    persistence_length: float
    maximum_degree: int
    diagnostic: Any


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_authoritative_refinement(schedule):
    basis = even_legendre_wlc_basis(18, 192)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004] + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=192,
    )
    nematic = finite.result.nematic.result
    return continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=schedule,
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=120,
        coexistence_max_iterations=120,
    )


def _evaluate_conditional_law():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    return derive_chapter5_wlc_population_kernel_conditional_law(asymptote)


def _run_smoke() -> int:
    basis = even_legendre_wlc_basis(8, 96)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.0, 0.08, -0.01, 0.002]),
        persistence_length=10.0,
    )
    lambda_effective = propagator.dominant_eigenvalue + 0.5
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    diagnostic = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=lambda_effective,
    )
    print("mode=smoke")
    print(
        f"smoke_tau={diagnostic.tail_gap:.12g} "
        f"smoke_g_even={diagnostic.top_two_even_spacing:.12g} "
        f"smoke_remainder_norm={diagnostic.remainder_norm:.12g} "
        f"smoke_triangle_bound={diagnostic.triangle_bound:.12g}"
    )
    print("full_continuation=SKIPPED/NOT RUN")
    print("status=not_run")
    print("check=passed: smoke validation only")
    return 0


def _source_closed(refinement: Any) -> bool:
    return all(
        (
            refinement.finite_roots_converged,
            refinement.tails_normalizable,
            refinement.physical_crossings,
            refinement.modal_cutoff_converged,
        )
    )


def _summary_status(refinement: Any, endpoints: Sequence[_Endpoint]) -> str:
    returned_schedule = tuple(refinement.schedule)
    if (
        returned_schedule != CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        or not _source_closed(refinement)
        or len(endpoints)
        != len(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    ):
        return "not_converged"
    if any(
        endpoint.diagnostic.near_degenerate_excited_subspace
        for endpoint in endpoints
    ):
        return "near_degenerate"
    return "closed"


def _final_modal_points(refinement: Any) -> list[Any]:
    points = []
    for persistence_length, degrees in (
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    ):
        matches = [
            point
            for point in refinement.points
            if point.persistence_length == persistence_length
            and point.maximum_degree == degrees[-1]
        ]
        if len(matches) == 1:
            points.append(matches[0])
    return points


def _evaluate_endpoints(
    refinement: Any,
    remainder_evaluator: Callable[..., Any],
) -> list[_Endpoint]:
    endpoints = []
    for point in _final_modal_points(refinement):
        phase = point.root.result.nematic.result
        diagnostic = remainder_evaluator(
            phase.state.propagator,
            phase.state.spectral_population,
            lambda_effective=phase.lambda_effective,
        )
        endpoints.append(
            _Endpoint(
                persistence_length=float(point.persistence_length),
                maximum_degree=int(point.maximum_degree),
                diagnostic=diagnostic,
            )
        )
    return endpoints


def _run_full(
    refinement_evaluator: Callable[[Any], Any],
    remainder_evaluator: Callable[..., Any],
    conditional_law_evaluator: Callable[[], Any],
    effective_power_evaluator: Callable[..., Any],
) -> int:
    refinement = refinement_evaluator(
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    )
    endpoints = _evaluate_endpoints(refinement, remainder_evaluator)
    law = conditional_law_evaluator()
    status = _summary_status(refinement, endpoints)
    source_values = (
        refinement.finite_roots_converged,
        refinement.tails_normalizable,
        refinement.physical_crossings,
        refinement.modal_cutoff_converged,
    )

    print("mode=full")
    print(
        "lp degree tau g_even R01 R11 leading_R01 leading_R11 "
        "remainder_norm triangle_bound triangle_allowance root_converged "
        "tail_normalizable physical_crossing modal_converged near_degenerate "
        "source_status status"
    )
    for endpoint in endpoints:
        diagnostic = endpoint.diagnostic
        persistence = endpoint.persistence_length
        exact_r01 = chapter5_wlc_population_kernel_r01(
            diagnostic.tail_gap,
            diagnostic.top_two_even_spacing,
        )
        exact_r11 = chapter5_wlc_population_kernel_r11(
            diagnostic.tail_gap,
            diagnostic.top_two_even_spacing,
        )
        leading_r01 = law.r01_amplitude * persistence**law.r01_power
        leading_r11 = law.r11_amplitude * persistence**law.r11_power
        booleans = " ".join(str(bool(value)).lower() for value in source_values)
        near_degenerate = str(
            bool(diagnostic.near_degenerate_excited_subspace)
        ).lower()
        print(
            f"{persistence:.12g} {endpoint.maximum_degree:d} "
            f"{diagnostic.tail_gap:.12g} "
            f"{diagnostic.top_two_even_spacing:.12g} "
            f"{exact_r01:.12g} {exact_r11:.12g} "
            f"{leading_r01:.12g} {leading_r11:.12g} "
            f"{diagnostic.remainder_norm:.12g} "
            f"{diagnostic.triangle_bound:.12g} "
            f"{diagnostic.triangle_allowance:.12g} "
            f"{booleans} {near_degenerate} {refinement.status} {status}"
        )

    if len(endpoints) >= 2:
        left = endpoints[0]
        right = endpoints[-1]
        powers = effective_power_evaluator(
            left_persistence_length=left.persistence_length,
            right_persistence_length=right.persistence_length,
            left_tail_gap=left.diagnostic.tail_gap,
            right_tail_gap=right.diagnostic.tail_gap,
            left_top_two_even_spacing=(
                left.diagnostic.top_two_even_spacing
            ),
            right_top_two_even_spacing=(
                right.diagnostic.top_two_even_spacing
            ),
        )
        print(
            f"effective_powers=evidence_label:{powers.evidence_label} "
            f"tau:{powers.tail_gap_power:.12g} "
            f"g_even:{powers.top_two_even_spacing_power:.12g} "
            f"R01:{powers.r01_power:.12g} R11:{powers.r11_power:.12g}"
        )
    print(f"source_status={refinement.status}")
    if status != "closed":
        print(f"check=failed: status={status}")
        return 1
    print("check=passed: full endpoint evidence closed")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    refinement_evaluator: Callable[[Any], Any] = _evaluate_authoritative_refinement,
    remainder_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_population_remainder,
    conditional_law_evaluator: Callable[[], Any] = _evaluate_conditional_law,
    effective_power_evaluator: Callable[..., Any] = (
        evaluate_chapter5_wlc_population_kernel_effective_powers
    ),
) -> int:
    """Run the smoke or authoritative full check and return its exit status."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke()
    return _run_full(
        refinement_evaluator,
        remainder_evaluator,
        conditional_law_evaluator,
        effective_power_evaluator,
    )


if __name__ == "__main__":
    raise SystemExit(main())

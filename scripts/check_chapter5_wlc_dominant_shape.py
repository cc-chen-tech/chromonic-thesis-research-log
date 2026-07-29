#!/usr/bin/env python3
"""Validate the finite-modal WLC dominant-shape bound at rigid endpoints."""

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
from chromonic.chapter5_wlc_dominant_shape import (
    evaluate_chapter5_wlc_dominant_shape_bound,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    continue_chapter5_wlc_infinite_rigid_refinement,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)

_CLOSED_REFINEMENT_STATUS = "wlc_infinite_rigid_refinement_converged"


@dataclass(frozen=True)
class _Endpoint:
    persistence_length: float
    maximum_degree: int
    predicted_localization_parameter: float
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
        initial_isotropic_molecular_density=finite.result.isotropic_molecular_density,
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


def _evaluate_asymptote():
    return solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)


def _run_smoke() -> int:
    basis = even_legendre_wlc_basis(12, 160)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.2, 0.11, -0.025, 0.006, -0.001, 0.0002]),
        persistence_length=30.0,
    )
    diagnostic = evaluate_chapter5_wlc_dominant_shape_bound(
        propagator,
        predicted_localization_parameter=20.0,
    )
    print("mode=smoke")
    print(
        f"smoke_alpha={diagnostic.trial.localization_parameter:.12g} "
        f"smoke_angle_bound={diagnostic.trial.angle.selected_sine_bound:.12g} "
        f"smoke_shape_bound={diagnostic.relative_shape_bound:.12g}"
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


def _final_modal_points(refinement: Any) -> list[Any]:
    points = []
    for persistence_length, degrees in CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE:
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
    shape_evaluator: Callable[..., Any],
    localization_amplitude: float,
) -> list[_Endpoint]:
    endpoints = []
    for point in _final_modal_points(refinement):
        predicted = float(localization_amplitude * point.persistence_length**0.8)
        phase = point.root.result.nematic.result
        diagnostic = shape_evaluator(
            phase.state.propagator,
            predicted_localization_parameter=predicted,
        )
        endpoints.append(
            _Endpoint(
                persistence_length=float(point.persistence_length),
                maximum_degree=int(point.maximum_degree),
                predicted_localization_parameter=predicted,
                diagnostic=diagnostic,
            )
        )
    return endpoints


def _summary_status(refinement: Any, endpoints: Sequence[_Endpoint]) -> str:
    if (
        tuple(refinement.schedule)
        != CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        or not _source_closed(refinement)
        or refinement.status != _CLOSED_REFINEMENT_STATUS
        or len(endpoints) != len(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    ):
        return "not_converged"
    if any(endpoint.diagnostic.status != "closed" for endpoint in endpoints):
        return "local_not_closed"
    if any(
        endpoint.diagnostic.source_maximum_degree != endpoint.maximum_degree
        or endpoint.diagnostic.analysis_maximum_degree != 2 * endpoint.maximum_degree
        for endpoint in endpoints
    ):
        return "dimension_mismatch"
    if any(
        not np.isfinite(endpoint.diagnostic.relative_shape_bound)
        or endpoint.diagnostic.relative_shape_bound >= 0.2
        for endpoint in endpoints
    ):
        return "shape_bound_too_large"
    if any(
        endpoint.diagnostic.direct_validation_upper
        > endpoint.diagnostic.relative_shape_bound
        + endpoint.diagnostic.bound_validation_allowance
        for endpoint in endpoints
    ):
        return "validation_failed"
    return "closed"


def _effective_power(left_x: float, right_x: float, left_y: float, right_y: float) -> float:
    if min(left_x, right_x, left_y, right_y) <= 0.0:
        return float("nan")
    return float(np.log(right_y / left_y) / np.log(right_x / left_x))


def _run_full(
    refinement_evaluator: Callable[[Any], Any],
    shape_evaluator: Callable[..., Any],
    asymptote_evaluator: Callable[[], Any],
) -> int:
    refinement = refinement_evaluator(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    asymptote = asymptote_evaluator()
    endpoints = _evaluate_endpoints(
        refinement,
        shape_evaluator,
        float(asymptote.localization_amplitude),
    )
    status = _summary_status(refinement, endpoints)
    source_values = (
        refinement.finite_roots_converged,
        refinement.tails_normalizable,
        refinement.physical_crossings,
        refinement.modal_cutoff_converged,
    )

    print("mode=full")
    print(
        "lp L analysis_L alpha_asym alpha_var alpha_ratio rayleigh residual "
        "top_gap residual_angle_bound defect_angle_bound selected_angle_bound "
        "tangent_map_norm global_map_norm trial_heat_relative_error "
        "heat_tail_relative_upper relative_shape_bound direct_validation_upper "
        "root_converged tail_normalizable physical_crossing modal_converged "
        "source_status local_status status"
    )
    for endpoint in endpoints:
        diagnostic = endpoint.diagnostic
        angle = diagnostic.trial.angle
        booleans = " ".join(str(bool(value)).lower() for value in source_values)
        print(
            f"{endpoint.persistence_length:.12g} {endpoint.maximum_degree:d} "
            f"{diagnostic.analysis_maximum_degree:d} "
            f"{endpoint.predicted_localization_parameter:.12g} "
            f"{diagnostic.trial.localization_parameter:.12g} "
            f"{diagnostic.trial.localization_ratio:.12g} "
            f"{angle.rayleigh_quotient:.12g} {angle.residual_norm:.12g} "
            f"{angle.top_two_even_spacing:.12g} "
            f"{angle.residual_sine_bound:.12g} "
            f"{angle.rayleigh_defect_sine_bound:.12g} "
            f"{angle.selected_sine_bound:.12g} "
            f"{diagnostic.tangent_map_norm:.12g} "
            f"{diagnostic.global_map_norm:.12g} "
            f"{diagnostic.trial_heat_relative_mismatch:.12g} "
            f"{diagnostic.heat_tail_relative_norm_upper:.12g} "
            f"{diagnostic.relative_shape_bound:.12g} "
            f"{diagnostic.direct_validation_upper:.12g} "
            f"{booleans} {refinement.status} {diagnostic.status} {status}"
        )

    if len(endpoints) >= 2:
        left = endpoints[0]
        right = endpoints[-1]
        print(
            "effective_powers=evidence_label:numerical_endpoint_evidence "
            f"alpha_var:{_effective_power(left.persistence_length, right.persistence_length, left.diagnostic.trial.localization_parameter, right.diagnostic.trial.localization_parameter):.12g} "
            f"relative_shape_bound:{_effective_power(left.persistence_length, right.persistence_length, left.diagnostic.relative_shape_bound, right.diagnostic.relative_shape_bound):.12g} "
            f"direct_validation:{_effective_power(left.persistence_length, right.persistence_length, left.diagnostic.direct_validation_upper, right.diagnostic.direct_validation_upper):.12g}"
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
    shape_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_dominant_shape_bound,
    asymptote_evaluator: Callable[[], Any] = _evaluate_asymptote,
) -> int:
    """Run the smoke or authoritative full check and return its exit status."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke()
    return _run_full(refinement_evaluator, shape_evaluator, asymptote_evaluator)


if __name__ == "__main__":
    raise SystemExit(main())

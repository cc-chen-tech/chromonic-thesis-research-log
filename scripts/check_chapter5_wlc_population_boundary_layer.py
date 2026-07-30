#!/usr/bin/env python3
"""Validate the annealed WLC population boundary-layer norm split."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from scripts.check_chapter5_wlc_population_remainder import (
    _evaluate_authoritative_refinement,
)
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_dominant_shape import (
    evaluate_chapter5_wlc_dominant_shape_bound,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_population_boundary_layer import (
    derive_chapter5_wlc_population_boundary_law,
    evaluate_chapter5_wlc_population_boundary_endpoint,
    evaluate_chapter5_wlc_population_boundary_universal,
)
from chromonic.chapter5_wlc_population_remainder import (
    evaluate_chapter5_wlc_population_remainder,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)

_CLOSED_REFINEMENT_STATUS = "wlc_infinite_rigid_refinement_converged"


@dataclass(frozen=True)
class _Endpoint:
    persistence_length: float
    maximum_degree: int
    remainder: Any
    shape: Any
    diagnostic: Any


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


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
    lambda_effective = propagator.dominant_eigenvalue + 0.2
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    remainder = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=lambda_effective,
    )
    shape = evaluate_chapter5_wlc_dominant_shape_bound(
        propagator,
        predicted_localization_parameter=20.0,
    )
    diagnostic = evaluate_chapter5_wlc_population_boundary_endpoint(
        remainder,
        shape,
        evaluate_chapter5_wlc_population_boundary_universal(),
    )
    print("mode=smoke")
    print(
        f"smoke_absolute_l2={diagnostic.absolute_l2:.12g} "
        f"smoke_relative_l2={diagnostic.relative_dominant_l2:.12g} "
        f"smoke_cross_profile_ratio={diagnostic.cross_profile_ratio:.12g}"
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
    remainder_evaluator: Callable[..., Any],
    shape_evaluator: Callable[..., Any],
    endpoint_evaluator: Callable[..., Any],
    universal: Any,
    localization_amplitude: float,
) -> list[_Endpoint]:
    endpoints = []
    for point in _final_modal_points(refinement):
        phase = point.root.result.nematic.result
        remainder = remainder_evaluator(
            phase.state.propagator,
            phase.state.spectral_population,
            phase.lambda_effective,
        )
        predicted_alpha = float(
            localization_amplitude * point.persistence_length**0.8
        )
        shape = shape_evaluator(
            phase.state.propagator,
            predicted_localization_parameter=predicted_alpha,
        )
        diagnostic = endpoint_evaluator(remainder, shape, universal)
        endpoints.append(
            _Endpoint(
                persistence_length=float(point.persistence_length),
                maximum_degree=int(point.maximum_degree),
                remainder=remainder,
                shape=shape,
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
    if any(
        endpoint.remainder.status != "closed"
        or endpoint.shape.status != "closed"
        or endpoint.diagnostic.status != "closed"
        for endpoint in endpoints
    ):
        return "local_not_closed"
    diagnostics = [endpoint.diagnostic for endpoint in endpoints]
    scalar_fields = (
        "absolute_l2",
        "dominant_l2",
        "relative_dominant_l2",
        "relative_population_l2",
        "cross_relative_l2",
        "diagonal_relative_l2",
        "excited_cross_relative_l2",
        "hminus_half_norm",
        "hminus_one_norm",
        "cross_profile_ratio",
    )
    if any(
        not np.isfinite(getattr(diagnostic, field))
        for diagnostic in diagnostics
        for field in scalar_fields
    ):
        return "nonfinite"
    left = diagnostics[0]
    right = diagnostics[-1]
    if not (
        right.absolute_l2 > left.absolute_l2
        and right.relative_dominant_l2 < left.relative_dominant_l2
        and right.hminus_one_norm < left.hminus_one_norm
        and np.all(
            np.abs(right.fixed_remainder_coefficients)
            < np.abs(left.fixed_remainder_coefficients)
        )
    ):
        return "topology_split_not_resolved"
    if abs(right.cross_profile_ratio - 1.0) >= 0.10:
        return "profile_not_converged"
    return "closed"


def _effective_power(left_x: float, right_x: float, left_y: float, right_y: float) -> float:
    if min(left_x, right_x, left_y, right_y) <= 0.0:
        return float("nan")
    return float(np.log(right_y / left_y) / np.log(right_x / left_x))


def _run_full(
    refinement_evaluator: Callable[[Any], Any],
    remainder_evaluator: Callable[..., Any],
    shape_evaluator: Callable[..., Any],
    endpoint_evaluator: Callable[..., Any],
    asymptote_evaluator: Callable[[], Any],
    universal_evaluator: Callable[[], Any],
) -> int:
    refinement = refinement_evaluator(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    asymptote = asymptote_evaluator()
    universal = universal_evaluator()
    law = derive_chapter5_wlc_population_boundary_law(asymptote)
    endpoints = _evaluate_endpoints(
        refinement,
        remainder_evaluator,
        shape_evaluator,
        endpoint_evaluator,
        universal,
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
        "lp L alpha tau g epsilon R01 absolute_l2 dominant_l2 "
        "relative_dominant_l2 relative_population_l2 cross_relative "
        "diagonal_relative excited_cross_relative Hm05 Hm1 P2 P4 P6 "
        "predicted_cross_relative cross_profile_ratio fixed_P2_profile_ratio "
        "root_converged tail_normalizable physical_crossing modal_converged "
        "source_status population_status shape_status local_status status"
    )
    for endpoint in endpoints:
        diagnostic = endpoint.diagnostic
        fixed = diagnostic.fixed_remainder_coefficients
        booleans = " ".join(str(bool(value)).lower() for value in source_values)
        print(
            f"{endpoint.persistence_length:.12g} {endpoint.maximum_degree:d} "
            f"{diagnostic.localization_parameter:.12g} "
            f"{diagnostic.tail_gap:.12g} "
            f"{diagnostic.top_two_even_spacing:.12g} "
            f"{diagnostic.epsilon:.12g} {diagnostic.r01:.12g} "
            f"{diagnostic.absolute_l2:.12g} {diagnostic.dominant_l2:.12g} "
            f"{diagnostic.relative_dominant_l2:.12g} "
            f"{diagnostic.relative_population_l2:.12g} "
            f"{diagnostic.cross_relative_l2:.12g} "
            f"{diagnostic.diagonal_relative_l2:.12g} "
            f"{diagnostic.excited_cross_relative_l2:.12g} "
            f"{diagnostic.hminus_half_norm:.12g} "
            f"{diagnostic.hminus_one_norm:.12g} "
            f"{fixed[0]:.12g} {fixed[1]:.12g} {fixed[2]:.12g} "
            f"{diagnostic.predicted_cross_relative_l2:.12g} "
            f"{diagnostic.cross_profile_ratio:.12g} "
            f"{diagnostic.fixed_p2_profile_ratio:.12g} "
            f"{booleans} {refinement.status} {endpoint.remainder.status} "
            f"{endpoint.shape.status} {diagnostic.status} {status}"
        )

    print(
        f"analytic_powers=claim_label:{law.claim_label} "
        f"absolute_l2:{law.absolute_l2_power:.12g} "
        f"relative_l2:{law.relative_l2_power:.12g} "
        f"Hminus_half:{law.sobolev_power(0.5):.12g} "
        f"Hminus_one:{law.sobolev_power(1.0):.12g} "
        f"fixed_mode:{law.fixed_mode_power:.12g}"
    )
    if len(endpoints) >= 2:
        left = endpoints[0]
        right = endpoints[-1]
        left_diagnostic = left.diagnostic
        right_diagnostic = right.diagnostic
        print(
            "effective_powers=evidence_label:numerical_endpoint_evidence "
            f"absolute_l2:{_effective_power(left.persistence_length, right.persistence_length, left_diagnostic.absolute_l2, right_diagnostic.absolute_l2):.12g} "
            f"relative_l2:{_effective_power(left.persistence_length, right.persistence_length, left_diagnostic.relative_dominant_l2, right_diagnostic.relative_dominant_l2):.12g} "
            f"cross_relative:{_effective_power(left.persistence_length, right.persistence_length, left_diagnostic.cross_relative_l2, right_diagnostic.cross_relative_l2):.12g} "
            f"Hminus_one:{_effective_power(left.persistence_length, right.persistence_length, left_diagnostic.hminus_one_norm, right_diagnostic.hminus_one_norm):.12g} "
            f"P2:{_effective_power(left.persistence_length, right.persistence_length, abs(left_diagnostic.fixed_remainder_coefficients[0]), abs(right_diagnostic.fixed_remainder_coefficients[0])):.12g}"
        )
    print(f"source_status={refinement.status}")
    if status != "closed":
        print(f"check=failed: status={status}")
        return 1
    print("check=passed: population boundary-layer split closed")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    refinement_evaluator: Callable[[Any], Any] = _evaluate_authoritative_refinement,
    remainder_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_population_remainder,
    shape_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_dominant_shape_bound,
    endpoint_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_population_boundary_endpoint,
    asymptote_evaluator: Callable[[], Any] = _evaluate_asymptote,
    universal_evaluator: Callable[[], Any] = evaluate_chapter5_wlc_population_boundary_universal,
) -> int:
    """Run the smoke or authoritative full population boundary-layer check."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke()
    return _run_full(
        refinement_evaluator,
        remainder_evaluator,
        shape_evaluator,
        endpoint_evaluator,
        asymptote_evaluator,
        universal_evaluator,
    )


if __name__ == "__main__":
    raise SystemExit(main())

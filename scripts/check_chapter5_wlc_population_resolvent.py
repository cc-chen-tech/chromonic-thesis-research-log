#!/usr/bin/env python3
"""Validate the finite-modal WLC population reduced-resolvent bound."""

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
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_population_resolvent import (
    chapter5_wlc_population_resolvent_evidence_status,
    evaluate_chapter5_wlc_population_resolvent_bound,
)


@dataclass(frozen=True)
class _Endpoint:
    persistence_length: float
    maximum_degree: int
    diagnostic: Any
    local_status: str
    root_converged: bool
    tail_normalizable: bool
    physical_crossing: bool
    modal_converged: bool


_FINITE_FIELDS = (
    "tail_gap",
    "top_two_even_spacing",
    "epsilon",
    "dominant_projection_squared",
    "reduced_resolvent_constant",
    "harmonic_resolvent_constant",
    "harmonic_resolvent_ratio",
    "cross_frobenius_norm",
    "cross_frobenius_bound",
    "excited_frobenius_norm",
    "second_order_frobenius_bound",
    "dominant_normalization_defect",
    "total_frobenius_norm",
    "total_frobenius_bound",
    "coefficient_remainder_norm",
    "coefficient_remainder_bound",
    "trace_defect",
    "population_coefficient_reconstruction_defect",
    "remainder_coefficient_reconstruction_defect",
)
_CLOSED_SOURCE_STATUS = "wlc_infinite_rigid_refinement_converged"


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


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
    diagnostic = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective=lambda_effective,
    )
    print("mode=smoke")
    print(
        f"smoke_tau={diagnostic.tail_gap:.12g} "
        f"smoke_g={diagnostic.top_two_even_spacing:.12g} "
        f"smoke_epsilon={diagnostic.epsilon:.12g} "
        f"smoke_kappa_R={diagnostic.reduced_resolvent_constant:.12g} "
        f"smoke_local_status="
        f"{chapter5_wlc_population_resolvent_evidence_status(diagnostic)}"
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
            refinement.status == _CLOSED_SOURCE_STATUS,
        )
    )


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
    resolvent_evaluator: Callable[..., Any],
    evidence_status_evaluator: Callable[[Any], str],
) -> list[_Endpoint]:
    endpoints = []
    for point in _final_modal_points(refinement):
        phase = point.root.result.nematic.result
        diagnostic = resolvent_evaluator(
            phase.state.propagator,
            phase.state.spectral_population,
            lambda_effective=phase.lambda_effective,
        )
        endpoints.append(
            _Endpoint(
                persistence_length=float(point.persistence_length),
                maximum_degree=int(point.maximum_degree),
                diagnostic=diagnostic,
                local_status=evidence_status_evaluator(diagnostic),
                root_converged=bool(point.root.converged),
                tail_normalizable=bool(
                    point.root.result.tails_normalizable
                ),
                physical_crossing=(
                    point.root.transition_direction == "isotropic_to_nematic"
                ),
                modal_converged=bool(refinement.modal_cutoff_converged),
            )
        )
    return endpoints


def _endpoint_finite_and_dimensionally_closed(endpoint: _Endpoint) -> bool:
    diagnostic = endpoint.diagnostic
    try:
        finite = all(np.isfinite(getattr(diagnostic, field)) for field in _FINITE_FIELDS)
        expected_modes = endpoint.maximum_degree // 2 + 1
        dimensions = (
            diagnostic.source_state_count == expected_modes
            and diagnostic.source_mode_count == expected_modes
        )
    except (AttributeError, TypeError):
        return False
    return bool(finite and dimensions)


def _summary_status(refinement: Any, endpoints: Sequence[_Endpoint]) -> str:
    returned_schedule = tuple(refinement.schedule)
    source_failure = (
        returned_schedule != CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        or not _source_closed(refinement)
        or len(endpoints)
        != len(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    )
    if source_failure:
        return "not_converged"
    if any(
        not _endpoint_finite_and_dimensionally_closed(endpoint)
        or endpoint.local_status != "closed"
        or not all(
            (
                endpoint.root_converged,
                endpoint.tail_normalizable,
                endpoint.physical_crossing,
                endpoint.modal_converged,
            )
        )
        for endpoint in endpoints
    ):
        return "not_converged"
    return "closed"


def _run_full(
    refinement_evaluator: Callable[[Any], Any],
    resolvent_evaluator: Callable[..., Any],
    evidence_status_evaluator: Callable[[Any], str],
) -> int:
    refinement = refinement_evaluator(
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    )
    endpoints = _evaluate_endpoints(
        refinement,
        resolvent_evaluator,
        evidence_status_evaluator,
    )
    status = _summary_status(refinement, endpoints)

    print("mode=full")
    print(
        "lp L tau g epsilon p_d2 kappa_R harmonic_ratio cross_norm "
        "cross_bound excited_norm second_bound dominant_defect "
        "total_matrix_norm total_matrix_bound coefficient_norm "
        "coefficient_bound trace_defect population_reconstruction "
        "remainder_reconstruction root_converged tail_normalizable "
        "physical_crossing modal_converged source_status remainder_status "
        "local_status status"
    )
    for endpoint in endpoints:
        diagnostic = endpoint.diagnostic
        row_status = (
            "closed"
            if status == "closed" and endpoint.local_status == "closed"
            else "not_converged"
        )
        booleans = " ".join(
            str(value).lower()
            for value in (
                endpoint.root_converged,
                endpoint.tail_normalizable,
                endpoint.physical_crossing,
                endpoint.modal_converged,
            )
        )
        print(
            f"{endpoint.persistence_length:.12g} {endpoint.maximum_degree:d} "
            f"{diagnostic.tail_gap:.12g} "
            f"{diagnostic.top_two_even_spacing:.12g} "
            f"{diagnostic.epsilon:.12g} "
            f"{diagnostic.dominant_projection_squared:.12g} "
            f"{diagnostic.reduced_resolvent_constant:.12g} "
            f"{diagnostic.harmonic_resolvent_ratio:.12g} "
            f"{diagnostic.cross_frobenius_norm:.12g} "
            f"{diagnostic.cross_frobenius_bound:.12g} "
            f"{diagnostic.excited_frobenius_norm:.12g} "
            f"{diagnostic.second_order_frobenius_bound:.12g} "
            f"{diagnostic.dominant_normalization_defect:.12g} "
            f"{diagnostic.total_frobenius_norm:.12g} "
            f"{diagnostic.total_frobenius_bound:.12g} "
            f"{diagnostic.coefficient_remainder_norm:.12g} "
            f"{diagnostic.coefficient_remainder_bound:.12g} "
            f"{diagnostic.trace_defect:.12g} "
            f"{diagnostic.population_coefficient_reconstruction_defect:.12g} "
            f"{diagnostic.remainder_coefficient_reconstruction_defect:.12g} "
            f"{booleans} {refinement.status} {diagnostic.status} "
            f"{endpoint.local_status} {row_status}"
        )

    harmonic_constant = float(np.pi**2 / 6.0)
    print(f"harmonic_constant={harmonic_constant:.12g}")
    if endpoints:
        kappas = [
            endpoint.diagnostic.reduced_resolvent_constant
            for endpoint in endpoints
        ]
        print(f"kappa_endpoint_range={min(kappas):.12g} {max(kappas):.12g}")
    print("uniform_kappa_control=OPEN/NOT PROVED")
    print(f"source_status={refinement.status}")
    if status != "closed":
        print(f"check=failed: status={status}")
        return 1
    print("check=passed: population resolvent bound closed")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    refinement_evaluator: Callable[[Any], Any] = _evaluate_authoritative_refinement,
    resolvent_evaluator: Callable[..., Any] = (
        evaluate_chapter5_wlc_population_resolvent_bound
    ),
    evidence_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_population_resolvent_evidence_status
    ),
) -> int:
    """Run the smoke or authoritative full check and return its exit status."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke()
    return _run_full(
        refinement_evaluator,
        resolvent_evaluator,
        evidence_status_evaluator,
    )


if __name__ == "__main__":
    raise SystemExit(main())

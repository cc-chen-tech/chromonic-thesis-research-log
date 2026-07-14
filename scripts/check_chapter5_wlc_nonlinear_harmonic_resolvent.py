#!/usr/bin/env python3
"""Validate nonlinear-WLC / matched-harmonic source-resolvent evidence."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_harmonic_galerkin_resolvent import (
    chapter5_wlc_harmonic_galerkin_evidence_status,
    evaluate_chapter5_wlc_harmonic_galerkin_resolvent,
)
from chromonic.chapter5_wlc_dominant_shape import (
    evaluate_chapter5_wlc_harmonic_trial,
)
from chromonic.chapter5_wlc_infinite import evaluate_chapter5_wlc_spectral_population
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status,
    compare_chapter5_wlc_nonlinear_harmonic_resolvent,
)
from chromonic.chapter5_wlc_population_resolvent import (
    chapter5_wlc_population_resolvent_evidence_status,
    evaluate_chapter5_wlc_population_resolvent_bound,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
    solve_chapter5_wlc_rigid_binodal_asymptote,
)
from scripts.check_chapter5_wlc_dominant_shape import _evaluate_asymptote
from scripts.check_chapter5_wlc_population_remainder import (
    _evaluate_authoritative_refinement,
)


_CLOSED_SOURCE_STATUS = "wlc_infinite_rigid_refinement_converged"


@dataclass(frozen=True)
class _Endpoint:
    persistence_length: float
    maximum_degree: int
    quadrature_points: int
    predicted_localization_parameter: float
    trial: Any
    comparison: Any
    population_status: str
    harmonic_status: str
    comparison_status: str
    root_converged: bool
    tail_normalizable: bool
    physical_crossing: bool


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
    nonlinear = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    alpha = 10.0
    harmonic = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        alpha,
        basis.maximum_degree,
        len(basis.grid.nodes),
    )
    comparison = compare_chapter5_wlc_nonlinear_harmonic_resolvent(
        propagator,
        nonlinear,
        harmonic,
        matched_localization_parameter=alpha,
    )
    print("mode=smoke")
    print(
        f"smoke_kappa_WLC={comparison.nonlinear_kappa:.12g} "
        f"smoke_kappa_harm={comparison.harmonic_kappa:.12g} "
        f"smoke_vector_gap={comparison.vector_gap:.12g}"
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


def _asymptote_evidence_status(result: Any) -> str:
    if not isinstance(result, Chapter5WLCRigidBinodalAsymptote):
        return "returned_data_not_closed"
    reference = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    actual = tuple(float(getattr(result, field.name)) for field in fields(reference))
    expected = tuple(
        float(getattr(reference, field.name)) for field in fields(reference)
    )
    if any(not np.isfinite(value) for value in (*actual, *expected)):
        return "nonfinite"
    tolerance = float(
        4096.0
        * np.finfo(float).eps
        * max(1.0, *(abs(value) for value in expected))
    )
    if any(abs(left - right) > tolerance for left, right in zip(actual, expected)):
        return "derived_identity_not_closed"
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
    localization_amplitude: float,
    trial_evaluator: Callable[..., Any],
    nonlinear_evaluator: Callable[..., Any],
    harmonic_evaluator: Callable[..., Any],
    comparison_evaluator: Callable[..., Any],
    population_status_evaluator: Callable[[Any], str],
    harmonic_status_evaluator: Callable[[Any], str],
    evidence_status_evaluator: Callable[[Any], str],
) -> list[_Endpoint]:
    endpoints = []
    for point in _final_modal_points(refinement):
        phase = point.root.result.nematic.result
        propagator = phase.state.propagator
        predicted = float(localization_amplitude * point.persistence_length**0.8)
        trial = trial_evaluator(propagator, predicted)
        alpha_var = float(trial.localization_parameter)
        nonlinear = nonlinear_evaluator(
            propagator,
            phase.state.spectral_population,
            phase.lambda_effective,
        )
        harmonic = harmonic_evaluator(
            alpha_var,
            int(point.maximum_degree),
            len(propagator.basis.grid.nodes),
        )
        comparison = comparison_evaluator(
            propagator,
            nonlinear,
            harmonic,
            matched_localization_parameter=alpha_var,
        )
        endpoints.append(
            _Endpoint(
                persistence_length=float(point.persistence_length),
                maximum_degree=int(point.maximum_degree),
                quadrature_points=len(propagator.basis.grid.nodes),
                predicted_localization_parameter=predicted,
                trial=trial,
                comparison=comparison,
                population_status=population_status_evaluator(nonlinear),
                harmonic_status=harmonic_status_evaluator(harmonic),
                comparison_status=evidence_status_evaluator(comparison),
                root_converged=bool(point.root.converged),
                tail_normalizable=bool(point.root.result.tails_normalizable),
                physical_crossing=(
                    point.root.transition_direction == "isotropic_to_nematic"
                ),
            )
        )
    return endpoints


def _summary_status(
    refinement: Any,
    endpoints: Sequence[_Endpoint],
    asymptote_status: str,
) -> str:
    expected_rows = tuple(
        (float(persistence_length), int(maximum_degree))
        for persistence_length, degrees in (
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        )
        for maximum_degree in degrees
    )
    try:
        returned_rows = tuple(
            (float(point.persistence_length), int(point.maximum_degree))
            for point in refinement.points
        )
    except (AttributeError, TypeError, ValueError):
        return "not_converged"
    if (
        tuple(refinement.schedule)
        != CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        or asymptote_status != "closed"
        or returned_rows != expected_rows
        or not _source_closed(refinement)
        or len(endpoints)
        != len(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    ):
        return "not_converged"
    for endpoint in endpoints:
        result = endpoint.comparison
        expected_states = endpoint.maximum_degree // 2 + 1
        try:
            trial_tolerance = float(
                1024.0
                * np.finfo(float).eps
                * max(1, expected_states**3)
                * max(
                    1.0,
                    endpoint.predicted_localization_parameter,
                    endpoint.trial.localization_parameter,
                )
            )
            finite = all(
                np.isfinite(value)
                for value in (
                    endpoint.predicted_localization_parameter,
                    endpoint.trial.predicted_localization_parameter,
                    endpoint.trial.localization_parameter,
                    endpoint.trial.localization_ratio,
                    result.nonlinear_kappa,
                    result.harmonic_kappa,
                    result.vector_gap,
                    result.relative_vector_gap,
                    result.vector_cosine,
                    result.polarization_defect,
                    result.identity_budget,
                )
            )
            provenance = all(
                (
                    endpoint.trial.status == "closed",
                    endpoint.trial.source_state_count == expected_states,
                    endpoint.trial.variational_interior,
                    abs(
                        endpoint.trial.predicted_localization_parameter
                        - endpoint.predicted_localization_parameter
                    )
                    <= trial_tolerance,
                    abs(
                        endpoint.trial.localization_ratio
                        - endpoint.trial.localization_parameter
                        / endpoint.predicted_localization_parameter
                    )
                    <= trial_tolerance,
                    result.source_state_count == expected_states,
                    result.maximum_degree == endpoint.maximum_degree,
                    result.quadrature_points == endpoint.quadrature_points,
                    result.matched_localization_parameter
                    == endpoint.trial.localization_parameter,
                    result.evidence_label == "finite_modal_identity",
                    result.asymptotic_status == "asymptotic_nonconvergence_open",
                )
            )
        except (AttributeError, TypeError):
            return "not_converged"
        if (
            not finite
            or not provenance
            or endpoint.population_status != "closed"
            or endpoint.harmonic_status != "closed"
            or endpoint.comparison_status != "closed"
            or not all(
                (
                    endpoint.root_converged,
                    endpoint.tail_normalizable,
                    endpoint.physical_crossing,
                )
            )
        ):
            return "not_converged"
    return "closed"


def _run_full(
    refinement_evaluator: Callable[[Any], Any],
    asymptote_evaluator: Callable[[], Any],
    asymptote_status_evaluator: Callable[[Any], str],
    trial_evaluator: Callable[..., Any],
    nonlinear_evaluator: Callable[..., Any],
    harmonic_evaluator: Callable[..., Any],
    comparison_evaluator: Callable[..., Any],
    population_status_evaluator: Callable[[Any], str],
    harmonic_status_evaluator: Callable[[Any], str],
    evidence_status_evaluator: Callable[[Any], str],
) -> int:
    refinement = refinement_evaluator(
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    )
    asymptote = asymptote_evaluator()
    asymptote_status = asymptote_status_evaluator(asymptote)
    endpoints = _evaluate_endpoints(
        refinement,
        float(asymptote.localization_amplitude),
        trial_evaluator,
        nonlinear_evaluator,
        harmonic_evaluator,
        comparison_evaluator,
        population_status_evaluator,
        harmonic_status_evaluator,
        evidence_status_evaluator,
    )
    status = _summary_status(refinement, endpoints, asymptote_status)

    print("mode=full")
    print(
        "lp L alpha_var C kappa_WLC kappa_harm vector_gap relative_gap cosine "
        "root_converged tail_normalizable physical_crossing source_status "
        "population_status harmonic_status comparison_status status"
    )
    for endpoint in endpoints:
        result = endpoint.comparison
        cutoff_ratio = endpoint.maximum_degree / np.sqrt(
            endpoint.trial.localization_parameter
        )
        booleans = " ".join(
            str(value).lower()
            for value in (
                endpoint.root_converged,
                endpoint.tail_normalizable,
                endpoint.physical_crossing,
            )
        )
        row_status = (
            "closed"
            if status == "closed"
            and endpoint.population_status == "closed"
            and endpoint.harmonic_status == "closed"
            and endpoint.comparison_status == "closed"
            else "not_converged"
        )
        print(
            f"{endpoint.persistence_length:.12g} {endpoint.maximum_degree:d} "
            f"{endpoint.trial.localization_parameter:.12g} {cutoff_ratio:.12g} "
            f"{result.nonlinear_kappa:.12g} {result.harmonic_kappa:.12g} "
            f"{result.vector_gap:.12g} {result.relative_vector_gap:.12g} "
            f"{result.vector_cosine:.12g} {booleans} {refinement.status} "
            f"{endpoint.population_status} {endpoint.harmonic_status} "
            f"{endpoint.comparison_status} {row_status}"
        )
    print("asymptotic_nonconvergence=OPEN/NOT PROVED")
    print(f"asymptote_status={asymptote_status}")
    print(f"source_status={refinement.status}")
    if status != "closed":
        print(f"check=failed: status={status}")
        return 1
    print("check=passed: nonlinear/harmonic finite endpoint comparison closed")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    refinement_evaluator: Callable[[Any], Any] = _evaluate_authoritative_refinement,
    asymptote_evaluator: Callable[[], Any] = _evaluate_asymptote,
    asymptote_status_evaluator: Callable[[Any], str] = _asymptote_evidence_status,
    trial_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_harmonic_trial,
    nonlinear_evaluator: Callable[..., Any] = (
        evaluate_chapter5_wlc_population_resolvent_bound
    ),
    harmonic_evaluator: Callable[..., Any] = (
        evaluate_chapter5_wlc_harmonic_galerkin_resolvent
    ),
    comparison_evaluator: Callable[..., Any] = (
        compare_chapter5_wlc_nonlinear_harmonic_resolvent
    ),
    population_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_population_resolvent_evidence_status
    ),
    harmonic_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_harmonic_galerkin_evidence_status
    ),
    evidence_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status
    ),
) -> int:
    """Run the smoke or authoritative full check and return its exit status."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke()
    return _run_full(
        refinement_evaluator,
        asymptote_evaluator,
        asymptote_status_evaluator,
        trial_evaluator,
        nonlinear_evaluator,
        harmonic_evaluator,
        comparison_evaluator,
        population_status_evaluator,
        harmonic_status_evaluator,
        evidence_status_evaluator,
    )


if __name__ == "__main__":
    raise SystemExit(main())

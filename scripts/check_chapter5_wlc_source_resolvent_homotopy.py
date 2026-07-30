#!/usr/bin/env python3
"""Validate the Chapter 5 WLC source-resolvent homotopy response."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from chromonic.chapter5_wlc_source_resolvent_homotopy import (
    chapter5_wlc_source_resolvent_homotopy_evidence_status,
    integrate_chapter5_wlc_source_resolvent_homotopy,
)
from scripts.check_chapter5_wlc_nonlinear_harmonic_resolvent import (
    _asymptote_evidence_status,
    _evaluate_asymptote,
)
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
    harmonic_generator: np.ndarray
    nonlinear_generator: np.ndarray
    trial: Any
    pair: Any
    homotopy: Any
    population_status: str
    harmonic_status: str
    pair_status: str
    homotopy_status: str
    root_converged: bool
    tail_normalizable: bool
    physical_crossing: bool


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _run_smoke() -> int:
    basis = even_legendre_wlc_basis(8, 96)
    persistence_length = 10.0
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.0, 0.08, -0.01, 0.002]),
        persistence_length=persistence_length,
    )
    harmonic = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        10.0,
        basis.maximum_degree,
        len(basis.grid.nodes),
    )
    result = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic.generator,
        persistence_length * propagator.generator,
    )
    print("mode=smoke")
    print(
        f"smoke_vector_gap={result.endpoint_vector_gap:.12g} "
        f"smoke_projection_gap={result.gap_projection:.12g} "
        f"smoke_projection_overlap={result.overlap_projection:.12g} "
        f"smoke_projection_deformation={result.deformation_projection:.12g}"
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
    localization_amplitude: float,
    trial_evaluator: Callable[..., Any],
    population_evaluator: Callable[..., Any],
    harmonic_evaluator: Callable[..., Any],
    pair_evaluator: Callable[..., Any],
    homotopy_evaluator: Callable[..., Any],
    population_status_evaluator: Callable[[Any], str],
    harmonic_status_evaluator: Callable[[Any], str],
    pair_status_evaluator: Callable[[Any], str],
    homotopy_status_evaluator: Callable[[Any], str],
) -> list[_Endpoint]:
    endpoints = []
    for point in _final_modal_points(refinement):
        phase = point.root.result.nematic.result
        propagator = phase.state.propagator
        predicted = float(localization_amplitude * point.persistence_length**0.8)
        trial = trial_evaluator(propagator, predicted)
        alpha = float(trial.localization_parameter)
        population = population_evaluator(
            propagator,
            phase.state.spectral_population,
            phase.lambda_effective,
        )
        quadrature_points = len(propagator.basis.grid.nodes)
        harmonic = harmonic_evaluator(
            alpha,
            int(point.maximum_degree),
            quadrature_points,
        )
        pair = pair_evaluator(
            propagator,
            population,
            harmonic,
            matched_localization_parameter=alpha,
        )
        homotopy = homotopy_evaluator(
            harmonic.generator,
            float(point.persistence_length) * propagator.generator,
            lower_order=24,
            upper_order=48,
        )
        endpoints.append(
            _Endpoint(
                persistence_length=float(point.persistence_length),
                maximum_degree=int(point.maximum_degree),
                quadrature_points=quadrature_points,
                predicted_localization_parameter=predicted,
                harmonic_generator=np.asarray(harmonic.generator),
                nonlinear_generator=(
                    float(point.persistence_length)
                    * np.asarray(propagator.generator)
                ),
                trial=trial,
                pair=pair,
                homotopy=homotopy,
                population_status=population_status_evaluator(population),
                harmonic_status=harmonic_status_evaluator(harmonic),
                pair_status=pair_status_evaluator(pair),
                homotopy_status=homotopy_status_evaluator(homotopy),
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
    asymptote_status: str,
    endpoints: Sequence[_Endpoint],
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
        or returned_rows != expected_rows
        or asymptote_status != "closed"
        or not _source_closed(refinement)
        or len(endpoints)
        != len(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)
    ):
        return "not_converged"
    for endpoint in endpoints:
        trial = endpoint.trial
        pair = endpoint.pair
        homotopy = endpoint.homotopy
        expected_states = endpoint.maximum_degree // 2 + 1
        try:
            tolerance = float(
                4096.0
                * np.finfo(float).eps
                * max(1, expected_states**3)
                * max(
                    1.0,
                    endpoint.predicted_localization_parameter,
                    trial.localization_parameter,
                    pair.vector_gap,
                    homotopy.endpoint_vector_gap,
                )
            )
            finite = all(
                np.isfinite(value)
                for value in (
                    endpoint.predicted_localization_parameter,
                    trial.predicted_localization_parameter,
                    trial.localization_parameter,
                    trial.localization_ratio,
                    pair.vector_gap,
                    homotopy.endpoint_vector_gap,
                    homotopy.gap_projection,
                    homotopy.overlap_projection,
                    homotopy.deformation_projection,
                    homotopy.gap_relative_norm,
                    homotopy.overlap_relative_norm,
                    homotopy.deformation_relative_norm,
                    homotopy.reconstruction_relative_defect,
                    homotopy.quadrature_relative_difference,
                    homotopy.minimum_dominant_gap,
                    homotopy.minimum_subdominant_spacing,
                    homotopy.minimum_source_projection_squared,
                )
            )
            provenance = all(
                (
                    trial.status == "closed",
                    trial.source_state_count == expected_states,
                    trial.variational_interior,
                    abs(
                        trial.predicted_localization_parameter
                        - endpoint.predicted_localization_parameter
                    )
                    <= tolerance,
                    abs(
                        trial.localization_ratio
                        - trial.localization_parameter
                        / endpoint.predicted_localization_parameter
                    )
                    <= tolerance,
                    pair.source_state_count == expected_states,
                    pair.maximum_degree == endpoint.maximum_degree,
                    pair.quadrature_points == endpoint.quadrature_points,
                    abs(pair.matched_localization_parameter - trial.localization_parameter)
                    <= tolerance,
                    homotopy.source_state_count == expected_states,
                    homotopy.lower_order == 24,
                    homotopy.upper_order == 48,
                    np.array_equal(
                        np.asarray(homotopy.harmonic_generator),
                        endpoint.harmonic_generator,
                    ),
                    np.array_equal(
                        np.asarray(homotopy.nonlinear_generator),
                        endpoint.nonlinear_generator,
                    ),
                    np.linalg.norm(
                        np.asarray(pair.difference_vector)
                        - np.asarray(homotopy.endpoint_difference)
                    )
                    <= tolerance,
                    abs(pair.vector_gap - homotopy.endpoint_vector_gap)
                    <= tolerance,
                )
            )
        except (AttributeError, TypeError, ValueError):
            return "not_converged"
        if (
            not finite
            or not provenance
            or endpoint.population_status != "closed"
            or endpoint.harmonic_status != "closed"
            or endpoint.pair_status != "closed"
            or endpoint.homotopy_status != "closed"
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
    population_evaluator: Callable[..., Any],
    harmonic_evaluator: Callable[..., Any],
    pair_evaluator: Callable[..., Any],
    homotopy_evaluator: Callable[..., Any],
    population_status_evaluator: Callable[[Any], str],
    harmonic_status_evaluator: Callable[[Any], str],
    pair_status_evaluator: Callable[[Any], str],
    homotopy_status_evaluator: Callable[[Any], str],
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
        population_evaluator,
        harmonic_evaluator,
        pair_evaluator,
        homotopy_evaluator,
        population_status_evaluator,
        harmonic_status_evaluator,
        pair_status_evaluator,
        homotopy_status_evaluator,
    )
    status = _summary_status(refinement, asymptote_status, endpoints)

    print("mode=full")
    print(
        "lp L alpha_var vector_gap projection_gap projection_overlap "
        "projection_deformation norm_gap norm_overlap norm_deformation "
        "reconstruction_defect quadrature_difference min_scaled_gap min_p2 "
        "root_converged tail_normalizable physical_crossing source_status "
        "population_status harmonic_status pair_status homotopy_status status"
    )
    for endpoint in endpoints:
        result = endpoint.homotopy
        row_status = (
            "closed"
            if status == "closed"
            and endpoint.population_status == "closed"
            and endpoint.harmonic_status == "closed"
            and endpoint.pair_status == "closed"
            and endpoint.homotopy_status == "closed"
            else "not_converged"
        )
        booleans = " ".join(
            str(value).lower()
            for value in (
                endpoint.root_converged,
                endpoint.tail_normalizable,
                endpoint.physical_crossing,
            )
        )
        print(
            f"{endpoint.persistence_length:.12g} {endpoint.maximum_degree:d} "
            f"{endpoint.trial.localization_parameter:.12g} "
            f"{result.endpoint_vector_gap:.12g} "
            f"{result.gap_projection:.12g} {result.overlap_projection:.12g} "
            f"{result.deformation_projection:.12g} "
            f"{result.gap_relative_norm:.12g} "
            f"{result.overlap_relative_norm:.12g} "
            f"{result.deformation_relative_norm:.12g} "
            f"{result.reconstruction_relative_defect:.12g} "
            f"{result.quadrature_relative_difference:.12g} "
            f"{result.minimum_dominant_gap / endpoint.trial.localization_parameter:.12g} "
            f"{result.minimum_source_projection_squared:.12g} {booleans} "
            f"{refinement.status} {endpoint.population_status} "
            f"{endpoint.harmonic_status} {endpoint.pair_status} "
            f"{endpoint.homotopy_status} {row_status}"
        )
    print("uniform_homotopy_control=OPEN/NOT PROVED")
    print(f"asymptote_status={asymptote_status}")
    print(f"source_status={refinement.status}")
    if status != "closed":
        print(f"check=failed: status={status}")
        return 1
    print("check=passed: WLC source-resolvent homotopy closed")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    refinement_evaluator: Callable[[Any], Any] = _evaluate_authoritative_refinement,
    asymptote_evaluator: Callable[[], Any] = _evaluate_asymptote,
    asymptote_status_evaluator: Callable[[Any], str] = _asymptote_evidence_status,
    trial_evaluator: Callable[..., Any] = evaluate_chapter5_wlc_harmonic_trial,
    population_evaluator: Callable[..., Any] = (
        evaluate_chapter5_wlc_population_resolvent_bound
    ),
    harmonic_evaluator: Callable[..., Any] = (
        evaluate_chapter5_wlc_harmonic_galerkin_resolvent
    ),
    pair_evaluator: Callable[..., Any] = (
        compare_chapter5_wlc_nonlinear_harmonic_resolvent
    ),
    homotopy_evaluator: Callable[..., Any] = (
        integrate_chapter5_wlc_source_resolvent_homotopy
    ),
    population_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_population_resolvent_evidence_status
    ),
    harmonic_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_harmonic_galerkin_evidence_status
    ),
    pair_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status
    ),
    homotopy_status_evaluator: Callable[[Any], str] = (
        chapter5_wlc_source_resolvent_homotopy_evidence_status
    ),
) -> int:
    """Run the smoke or authoritative full check."""

    arguments = _arguments(argv)
    if arguments.mode == "smoke":
        return _run_smoke()
    return _run_full(
        refinement_evaluator,
        asymptote_evaluator,
        asymptote_status_evaluator,
        trial_evaluator,
        population_evaluator,
        harmonic_evaluator,
        pair_evaluator,
        homotopy_evaluator,
        population_status_evaluator,
        harmonic_status_evaluator,
        pair_status_evaluator,
        homotopy_status_evaluator,
    )


if __name__ == "__main__":
    raise SystemExit(main())

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_wlc_source_resolvent_homotopy as homotopy_checker
import chromonic.chapter5_wlc_source_resolvent_homotopy as homotopy_module
from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    evaluate_chapter5_wlc_source_resolvent_vector,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_source_resolvent_homotopy import (
    evaluate_chapter5_wlc_source_resolvent_response,
    integrate_chapter5_wlc_source_resolvent_homotopy,
)


def _matrix_pair():
    seed = np.array(
        [
            [1.0, 0.3, -0.2, 0.1],
            [0.3, -0.7, 0.25, -0.15],
            [-0.2, 0.25, 0.4, 0.2],
            [0.1, -0.15, 0.2, 1.4],
        ]
    )
    generator = 0.5 * (seed + seed.T)
    direction_seed = np.array(
        [
            [0.2, -0.1, 0.05, 0.03],
            [-0.1, 0.4, 0.08, -0.02],
            [0.05, 0.08, -0.3, 0.07],
            [0.03, -0.02, 0.07, 0.1],
        ]
    )
    direction = 0.5 * (direction_seed + direction_seed.T)
    return generator, direction


def _checker_refinement():
    points = []
    final_sources = []
    for persistence_length, degrees in CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE:
        for maximum_degree in degrees:
            count = maximum_degree // 2 + 1
            generator = np.diag(np.linspace(-2.0, 0.0, count))
            generator[0, -1] = generator[-1, 0] = 0.01 * persistence_length
            propagator = SimpleNamespace(
                generator=generator,
                basis=SimpleNamespace(
                    maximum_degree=maximum_degree,
                    grid=SimpleNamespace(nodes=np.arange(192)),
                ),
            )
            population = object()
            multiplier = 2.0 + persistence_length / 100 + maximum_degree / 1000
            phase = SimpleNamespace(
                lambda_effective=multiplier,
                state=SimpleNamespace(
                    propagator=propagator,
                    spectral_population=population,
                ),
            )
            root = SimpleNamespace(
                converged=True,
                transition_direction="isotropic_to_nematic",
                result=SimpleNamespace(
                    tails_normalizable=True,
                    nematic=SimpleNamespace(result=phase),
                ),
            )
            points.append(
                SimpleNamespace(
                    persistence_length=persistence_length,
                    maximum_degree=maximum_degree,
                    root=root,
                )
            )
            if maximum_degree == degrees[-1]:
                final_sources.append(
                    (persistence_length, propagator, population, multiplier)
                )
    return (
        SimpleNamespace(
            schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
            points=tuple(points),
            finite_roots_converged=True,
            tails_normalizable=True,
            physical_crossings=True,
            modal_cutoff_converged=True,
            status="wlc_infinite_rigid_refinement_converged",
        ),
        final_sources,
    )


def _checker_dependencies(final_sources):
    seen = SimpleNamespace(trials=[], populations=[], harmonics=[], pairs=[], homotopies=[])
    source_index = {id(source[1]): index for index, source in enumerate(final_sources)}

    def trial_evaluator(propagator, predicted_localization_parameter):
        index = source_index[id(propagator)]
        alpha = 6.5 + index
        seen.trials.append((propagator, predicted_localization_parameter))
        return SimpleNamespace(
            source_state_count=propagator.basis.maximum_degree // 2 + 1,
            predicted_localization_parameter=predicted_localization_parameter,
            localization_parameter=alpha,
            localization_ratio=alpha / predicted_localization_parameter,
            variational_interior=True,
            status="closed",
        )

    def population_evaluator(propagator, population, lambda_effective):
        index = source_index[id(propagator)]
        seen.populations.append((propagator, population, lambda_effective))
        return SimpleNamespace(index=index, reduced_resolvent_constant=2.0 + index / 10)

    def harmonic_evaluator(alpha, maximum_degree, quadrature_points):
        index = int(round(alpha - 6.5))
        count = maximum_degree // 2 + 1
        generator = np.diag(np.linspace(-3.0, -1.0, count))
        generator[0, -1] = generator[-1, 0] = 0.02 * (index + 1)
        result = SimpleNamespace(
            index=index,
            localization_parameter=alpha,
            maximum_degree=maximum_degree,
            quadrature_points=quadrature_points,
            source_state_count=count,
            reduced_resolvent_constant=1.4,
            generator=generator,
        )
        seen.harmonics.append((alpha, maximum_degree, quadrature_points, result))
        return result

    def pair_evaluator(
        propagator,
        population,
        harmonic,
        *,
        matched_localization_parameter,
    ):
        count = harmonic.source_state_count
        difference = np.linspace(0.1, 0.2, count) * (harmonic.index + 1)
        result = SimpleNamespace(
            source_state_count=count,
            maximum_degree=harmonic.maximum_degree,
            quadrature_points=harmonic.quadrature_points,
            matched_localization_parameter=matched_localization_parameter,
            difference_vector=difference,
            vector_gap=float(np.linalg.norm(difference)),
            status="closed",
        )
        seen.pairs.append((propagator, population, harmonic, matched_localization_parameter, result))
        return result

    def homotopy_evaluator(
        harmonic_generator,
        nonlinear_generator,
        lower_order=24,
        upper_order=48,
    ):
        index = next(
            index
            for index, harmonic in enumerate(seen.harmonics)
            if harmonic[3].generator is harmonic_generator
        )
        pair = seen.pairs[index][-1]
        result = SimpleNamespace(
            source_state_count=len(harmonic_generator),
            lower_order=lower_order,
            upper_order=upper_order,
            harmonic_generator=harmonic_generator,
            nonlinear_generator=nonlinear_generator,
            endpoint_difference=pair.difference_vector,
            endpoint_vector_gap=pair.vector_gap,
            gap_projection=-0.1,
            overlap_projection=-0.05,
            deformation_projection=1.15,
            gap_relative_norm=0.2,
            overlap_relative_norm=0.04,
            deformation_relative_norm=1.2,
            reconstruction_relative_defect=1e-14,
            quadrature_relative_difference=2e-14,
            minimum_dominant_gap=1.8,
            minimum_subdominant_spacing=1.1,
            minimum_source_projection_squared=0.02,
            status="closed",
        )
        seen.homotopies.append(
            (harmonic_generator, nonlinear_generator, lower_order, upper_order, result)
        )
        return result

    return seen, trial_evaluator, population_evaluator, harmonic_evaluator, pair_evaluator, homotopy_evaluator


def _run_full_checker(
    refinement,
    final_sources,
    *,
    homotopy_evaluator=None,
    homotopy_status_evaluator=None,
):
    dependencies = _checker_dependencies(final_sources)
    seen, trial, population, harmonic, pair, default_homotopy = dependencies
    return (
        homotopy_checker.main(
            ["--mode", "full"],
            refinement_evaluator=lambda schedule: refinement,
            asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
            asymptote_status_evaluator=lambda result: "closed",
            trial_evaluator=trial,
            population_evaluator=population,
            harmonic_evaluator=harmonic,
            pair_evaluator=pair,
            homotopy_evaluator=homotopy_evaluator or default_homotopy,
            population_status_evaluator=lambda result: "closed",
            harmonic_status_evaluator=lambda result: "closed",
            pair_status_evaluator=lambda result: "closed",
            homotopy_status_evaluator=(
                homotopy_status_evaluator or (lambda result: result.status)
            ),
        ),
        seen,
        default_homotopy,
    )


def test_source_resolvent_response_matches_direct_vector_and_component_sum():
    generator, direction = _matrix_pair()
    result = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    direct = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues,
        eigenvectors,
    )

    assert np.allclose(result.source_vector, direct.vector, atol=2e-14)
    assert np.allclose(
        result.source_vector_derivative,
        result.gap_component
        + result.overlap_component
        + result.deformation_component,
        atol=result.identity_budget,
    )
    assert result.status == "closed"


def test_source_resolvent_response_matches_centered_finite_difference():
    generator, direction = _matrix_pair()
    result = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    errors = []
    for step in (1.0e-3, 5.0e-4, 2.5e-4):
        endpoint_vectors = []
        for sign in (-1.0, 1.0):
            eigenvalues, eigenvectors = np.linalg.eigh(
                generator + sign * step * direction
            )
            endpoint_vectors.append(
                evaluate_chapter5_wlc_source_resolvent_vector(
                    eigenvalues,
                    eigenvectors,
                ).vector
            )
        finite_difference = (
            endpoint_vectors[1] - endpoint_vectors[0]
        ) / (2.0 * step)
        errors.append(
            np.linalg.norm(finite_difference - result.source_vector_derivative)
        )

    assert errors[0] > 3.5 * errors[1]
    assert errors[1] > 3.5 * errors[2]
    assert errors[-1] < 4.0e-7


def test_source_resolvent_response_is_affine_scale_invariant():
    generator, direction = _matrix_pair()
    baseline = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    transformed = evaluate_chapter5_wlc_source_resolvent_response(
        7.0 * generator + 13.0 * np.eye(len(generator)),
        7.0 * direction,
    )

    for field in (
        "source_vector",
        "source_vector_derivative",
        "gap_component",
        "overlap_component",
        "deformation_component",
    ):
        assert np.allclose(getattr(transformed, field), getattr(baseline, field), atol=2e-13)


def test_source_resolvent_response_budget_is_scalar_shift_invariant():
    generator, direction = _matrix_pair()
    baseline = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)
    shifted = evaluate_chapter5_wlc_source_resolvent_response(
        generator + 1.0e8 * np.eye(len(generator)),
        direction,
    )
    perturbation = np.zeros_like(shifted.deformation_component)
    perturbation[0] = 1.0e-4

    assert shifted.spectral_budget == pytest.approx(
        baseline.spectral_budget,
        rel=5.0e-8,
    )
    assert shifted.identity_budget == pytest.approx(
        baseline.identity_budget,
        rel=5.0e-8,
    )
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_response_evidence_status(
            replace(
                shifted,
                deformation_component=shifted.deformation_component + perturbation,
            )
        )
        == "derived_identity_not_closed"
    )


def test_source_resolvent_response_is_frozen_and_evidence_recomputes():
    generator, direction = _matrix_pair()
    result = evaluate_chapter5_wlc_source_resolvent_response(generator, direction)

    with pytest.raises(FrozenInstanceError):
        result.dominant_gap = 1.0
    assert not result.source_vector.flags.writeable
    with pytest.raises(ValueError):
        result.source_vector[0] = 0.0
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_response_evidence_status(
            result
        )
        == "closed"
    )
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_response_evidence_status(
            replace(
                result,
                deformation_component=2.0 * result.deformation_component,
            )
        )
        == "derived_identity_not_closed"
    )


def test_source_resolvent_response_rejects_malformed_matrices():
    generator, direction = _matrix_pair()
    with pytest.raises(ValueError, match="symmetric"):
        evaluate_chapter5_wlc_source_resolvent_response(
            generator,
            direction + np.triu(np.ones_like(direction), 1),
        )
    with pytest.raises(ValueError, match="three states"):
        evaluate_chapter5_wlc_source_resolvent_response(
            generator[:2, :2],
            direction[:2, :2],
        )


def test_source_resolvent_homotopy_reconstructs_endpoint_difference():
    harmonic, direction = _matrix_pair()
    nonlinear = harmonic + 0.8 * direction
    result = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        nonlinear,
    )
    endpoint_difference = result.nonlinear_vector - result.harmonic_vector
    reconstructed = (
        result.gap_integral
        + result.overlap_integral
        + result.deformation_integral
    )

    assert np.linalg.norm(endpoint_difference - reconstructed) <= (
        result.reconstruction_tolerance
    )
    assert (
        result.gap_projection
        + result.overlap_projection
        + result.deformation_projection
    ) == pytest.approx(1.0, abs=result.reconstruction_tolerance)
    assert result.lower_order == 24
    assert result.upper_order == 48
    assert result.status == "closed"


def test_source_resolvent_homotopy_is_affine_scale_invariant():
    harmonic, direction = _matrix_pair()
    nonlinear = harmonic + 0.8 * direction
    baseline = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        nonlinear,
    )
    transformed = integrate_chapter5_wlc_source_resolvent_homotopy(
        5.0 * harmonic + 9.0 * np.eye(len(harmonic)),
        5.0 * nonlinear + 9.0 * np.eye(len(harmonic)),
    )
    shifted = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic + 1.0e6 * np.eye(len(harmonic)),
        nonlinear + 1.0e6 * np.eye(len(harmonic)),
    )

    for field in (
        "endpoint_difference",
        "gap_integral",
        "overlap_integral",
        "deformation_integral",
    ):
        assert np.allclose(getattr(transformed, field), getattr(baseline, field), atol=3e-12)
        assert np.allclose(getattr(shifted, field), getattr(baseline, field), atol=2e-10)
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_homotopy_evidence_status(
            shifted
        )
        == "closed"
    )


def test_source_resolvent_homotopy_includes_endpoint_spectral_margins():
    seed = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ]
    )
    eigenvectors, _ = np.linalg.qr(seed)
    harmonic = eigenvectors @ np.diag([-4.0, -2.0, 0.0]) @ eigenvectors.T
    nonlinear = eigenvectors @ np.diag([-3.0, -2.0, -1.2]) @ eigenvectors.T
    result = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        nonlinear,
    )
    direction = nonlinear - harmonic
    endpoints = (
        evaluate_chapter5_wlc_source_resolvent_response(harmonic, direction),
        evaluate_chapter5_wlc_source_resolvent_response(nonlinear, direction),
    )

    assert result.minimum_dominant_gap == pytest.approx(
        min(endpoint.dominant_gap for endpoint in endpoints)
    )
    assert result.minimum_subdominant_spacing == pytest.approx(
        min(endpoint.subdominant_spacing for endpoint in endpoints)
    )
    assert result.minimum_source_projection_squared == pytest.approx(
        min(endpoint.source_projection**2 for endpoint in endpoints)
    )


def test_source_resolvent_homotopy_evidence_recomputes_path():
    harmonic, direction = _matrix_pair()
    result = integrate_chapter5_wlc_source_resolvent_homotopy(
        harmonic,
        harmonic + 0.8 * direction,
    )

    assert not result.deformation_integral.flags.writeable
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_homotopy_evidence_status(
            result
        )
        == "closed"
    )
    assert (
        homotopy_module.chapter5_wlc_source_resolvent_homotopy_evidence_status(
            replace(
                result,
                deformation_projection=0.5 * result.deformation_projection,
            )
        )
        == "derived_identity_not_closed"
    )


def test_source_resolvent_homotopy_checker_smoke_truthfully_skips_full(capsys):
    status = homotopy_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_continuation=SKIPPED/NOT RUN" in output
    assert "status=not_run" in output
    assert "check=passed: smoke validation only" in output
    assert "uniform_homotopy_control=OPEN/NOT PROVED" not in output


def test_source_resolvent_homotopy_full_checker_binds_endpoint_generators(capsys):
    refinement, final_sources = _checker_refinement()
    dependencies = _checker_dependencies(final_sources)
    seen, trial, population, harmonic, pair, homotopy = dependencies
    schedules = []

    def refinement_evaluator(schedule):
        schedules.append(schedule)
        return refinement

    status = homotopy_checker.main(
        ["--mode", "full"],
        refinement_evaluator=refinement_evaluator,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        population_evaluator=population,
        harmonic_evaluator=harmonic,
        pair_evaluator=pair,
        homotopy_evaluator=homotopy,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        pair_status_evaluator=lambda result: "closed",
        homotopy_status_evaluator=lambda result: result.status,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert schedules == [CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    assert schedules[0] is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    assert len(seen.homotopies) == len(final_sources) == 9
    for index, (source, call) in enumerate(zip(final_sources, seen.homotopies)):
        persistence_length, propagator, _, _ = source
        harmonic_result = seen.harmonics[index][3]
        assert call[0] is harmonic_result.generator
        assert np.array_equal(call[1], persistence_length * propagator.generator)
        assert call[2:4] == (24, 48)
    assert sum(line[:1].isdigit() for line in output.splitlines()) == 9


@pytest.mark.parametrize("mutation", ["truncate", "reorder"])
def test_source_resolvent_homotopy_full_checker_rejects_incomplete_schedule(
    mutation,
    capsys,
):
    refinement, final_sources = _checker_refinement()
    points = list(refinement.points)
    if mutation == "truncate":
        points.pop(0)
    else:
        points[0], points[1] = points[1], points[0]
    malformed = SimpleNamespace(**vars(refinement))
    malformed.points = tuple(points)

    status, seen, _ = _run_full_checker(malformed, final_sources)
    output = capsys.readouterr().out

    assert status == 1
    assert "check=failed: status=not_converged" in output
    assert len(seen.homotopies) <= 9


def test_source_resolvent_homotopy_full_checker_rejects_relabeled_endpoint(capsys):
    refinement, final_sources = _checker_refinement()
    dependencies = _checker_dependencies(final_sources)
    seen, trial, population, harmonic, pair, default_homotopy = dependencies

    def relabeled_homotopy(harmonic_generator, nonlinear_generator, **kwargs):
        result = default_homotopy(harmonic_generator, nonlinear_generator, **kwargs)
        return SimpleNamespace(
            **{
                **vars(result),
                "nonlinear_generator": nonlinear_generator + np.eye(len(nonlinear_generator)),
            }
        )

    status = homotopy_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        population_evaluator=population,
        harmonic_evaluator=harmonic,
        pair_evaluator=pair,
        homotopy_evaluator=relabeled_homotopy,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        pair_status_evaluator=lambda result: "closed",
        homotopy_status_evaluator=lambda result: result.status,
    )
    output = capsys.readouterr().out

    assert status == 1
    assert len(seen.homotopies) == 9
    assert "check=failed: status=not_converged" in output


def test_source_resolvent_homotopy_full_checker_rechecks_every_path(capsys):
    refinement, final_sources = _checker_refinement()
    calls = []

    def status_evaluator(result):
        calls.append(result)
        return "derived_identity_not_closed" if len(calls) == 4 else "closed"

    status, seen, _ = _run_full_checker(
        refinement,
        final_sources,
        homotopy_status_evaluator=status_evaluator,
    )
    output = capsys.readouterr().out

    assert status == 1
    assert len(calls) == len(seen.homotopies) == 9
    assert "check=failed: status=not_converged" in output


def test_source_resolvent_homotopy_full_output_preserves_claim_boundary(capsys):
    refinement, final_sources = _checker_refinement()

    status, _, _ = _run_full_checker(refinement, final_sources)
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert lines[1] == (
        "lp L alpha_var vector_gap projection_gap projection_overlap "
        "projection_deformation norm_gap norm_overlap norm_deformation "
        "reconstruction_defect quadrature_difference min_scaled_gap min_p2 "
        "root_converged tail_normalizable physical_crossing source_status "
        "population_status harmonic_status pair_status homotopy_status status"
    )
    assert sum(line[:1].isdigit() for line in lines) == 9
    assert "uniform_homotopy_control=OPEN/NOT PROVED" in lines
    assert lines[-1] == "check=passed: WLC source-resolvent homotopy closed"

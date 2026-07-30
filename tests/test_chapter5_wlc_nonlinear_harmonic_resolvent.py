from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import (
    check_chapter5_wlc_nonlinear_harmonic_resolvent as comparison_checker,
)
import chromonic.chapter5_wlc_nonlinear_harmonic_resolvent as comparison_module
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_harmonic_galerkin_resolvent import (
    evaluate_chapter5_wlc_harmonic_galerkin_resolvent,
)
from chromonic.chapter5_wlc_infinite import evaluate_chapter5_wlc_spectral_population
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_nonlinear_harmonic_resolvent import (
    compare_chapter5_wlc_nonlinear_harmonic_resolvent,
    evaluate_chapter5_wlc_source_resolvent_vector,
)
from chromonic.chapter5_wlc_population_resolvent import (
    evaluate_chapter5_wlc_population_resolvent_bound,
)


def _eigensystem():
    eigenvalues = np.array([-5.0, -2.0, -0.5])
    seed = np.array(
        [[1.0, 2.0, 3.0], [2.0, -1.0, 1.0], [1.0, 1.0, -1.0]]
    )
    eigenvectors, _ = np.linalg.qr(seed)
    return eigenvalues, eigenvectors


def _checker_refinement(
    *,
    schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    source_status="wlc_infinite_rigid_refinement_converged",
):
    points = []
    final_sources = []
    for persistence_length, degrees in schedule:
        for maximum_degree in degrees:
            propagator = SimpleNamespace(
                basis=SimpleNamespace(
                    maximum_degree=maximum_degree,
                    grid=SimpleNamespace(nodes=np.arange(192)),
                )
            )
            population = object()
            multiplier = 2.0 + 0.01 * persistence_length + maximum_degree / 1000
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
                final_sources.append((propagator, population, multiplier))
    return (
        SimpleNamespace(
            schedule=schedule,
            points=tuple(points),
            finite_roots_converged=True,
            tails_normalizable=True,
            physical_crossings=True,
            modal_cutoff_converged=True,
            status=source_status,
        ),
        final_sources,
    )


def _checker_dependencies(final_sources):
    source_indices = {
        (id(propagator), id(population), multiplier): index
        for index, (propagator, population, multiplier) in enumerate(final_sources)
    }
    seen = SimpleNamespace(
        trials=[],
        nonlinear=[],
        harmonic=[],
        comparisons=[],
    )

    def trial_evaluator(propagator, predicted_localization_parameter):
        index = next(
            index
            for index, (source, _, _) in enumerate(final_sources)
            if source is propagator
        )
        seen.trials.append((propagator, predicted_localization_parameter))
        localization_parameter = 6.5 + index
        return SimpleNamespace(
            source_state_count=propagator.basis.maximum_degree // 2 + 1,
            predicted_localization_parameter=predicted_localization_parameter,
            localization_parameter=localization_parameter,
            localization_ratio=(
                localization_parameter / predicted_localization_parameter
            ),
            variational_interior=True,
            status="closed",
        )

    def nonlinear_evaluator(propagator, population, lambda_effective):
        key = (id(propagator), id(population), lambda_effective)
        index = source_indices[key]
        seen.nonlinear.append((propagator, population, lambda_effective))
        return SimpleNamespace(index=index, reduced_resolvent_constant=2.0 + index / 10)

    def harmonic_evaluator(alpha, maximum_degree, quadrature_points):
        seen.harmonic.append((alpha, maximum_degree, quadrature_points))
        return SimpleNamespace(
            localization_parameter=alpha,
            maximum_degree=maximum_degree,
            quadrature_points=quadrature_points,
            reduced_resolvent_constant=1.4,
        )

    def comparison_evaluator(
        propagator,
        nonlinear,
        harmonic,
        *,
        matched_localization_parameter,
    ):
        seen.comparisons.append(
            (propagator, nonlinear, harmonic, matched_localization_parameter)
        )
        return SimpleNamespace(
            source_state_count=harmonic.maximum_degree // 2 + 1,
            maximum_degree=harmonic.maximum_degree,
            quadrature_points=harmonic.quadrature_points,
            matched_localization_parameter=matched_localization_parameter,
            nonlinear_kappa=nonlinear.reduced_resolvent_constant,
            harmonic_kappa=harmonic.reduced_resolvent_constant,
            vector_gap=0.4,
            relative_vector_gap=0.3,
            vector_cosine=0.95,
            polarization_defect=0.0,
            identity_budget=1e-10,
            evidence_label="finite_modal_identity",
            asymptotic_status="asymptotic_nonconvergence_open",
            status="closed",
        )

    return seen, trial_evaluator, nonlinear_evaluator, harmonic_evaluator, comparison_evaluator


def test_source_resolvent_vector_matches_direct_eigenpair_sum():
    eigenvalues, eigenvectors = _eigensystem()
    result = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues,
        eigenvectors,
    )
    dominant = len(eigenvalues) - 1
    projections = eigenvectors[0]
    gaps = eigenvalues[dominant] - eigenvalues[:dominant]
    direct = eigenvectors[:, :dominant] @ (
        gaps[-1]
        * projections[:dominant]
        / (abs(projections[dominant]) * gaps)
    )

    assert np.allclose(result.vector, direct, atol=2e-15)
    assert result.vector_norm_squared == pytest.approx(np.dot(direct, direct), rel=2e-15)
    assert result.vector_norm_squared == pytest.approx(
        result.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert result.status == "closed"


def test_source_resolvent_vector_is_sign_and_scalar_shift_invariant():
    eigenvalues, eigenvectors = _eigensystem()
    baseline = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues,
        eigenvectors,
    )
    signs = np.array([-1.0, 1.0, -1.0])
    changed = evaluate_chapter5_wlc_source_resolvent_vector(
        eigenvalues + 17.0,
        eigenvectors * signs[None, :],
    )

    assert np.allclose(changed.vector, baseline.vector, atol=2e-15)
    assert changed.reduced_resolvent_constant == pytest.approx(
        baseline.reduced_resolvent_constant,
        rel=2e-15,
    )


def _real_finite_pair():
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
    nonlinear = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    harmonic = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        18.0,
        12,
        160,
    )
    result = compare_chapter5_wlc_nonlinear_harmonic_resolvent(
        propagator,
        nonlinear,
        harmonic,
        matched_localization_parameter=18.0,
    )
    return result, nonlinear, harmonic


def test_real_finite_pair_closes_vector_gap_identity():
    result, nonlinear, harmonic = _real_finite_pair()

    expected_gap_squared = (
        result.nonlinear_kappa
        + result.harmonic_kappa
        - 2.0
        * np.sqrt(result.nonlinear_kappa * result.harmonic_kappa)
        * result.vector_cosine
    )
    assert result.vector_gap**2 == pytest.approx(expected_gap_squared, abs=2e-14)
    assert result.relative_vector_gap == pytest.approx(
        result.vector_gap / np.sqrt(result.nonlinear_kappa),
        rel=2e-15,
    )
    assert result.nonlinear_kappa == pytest.approx(
        nonlinear.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert result.harmonic_kappa == pytest.approx(
        harmonic.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert result.status == "closed"
    assert (
        comparison_module.chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status(
            result
        )
        == "closed"
    )
    assert (
        comparison_module.chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status(
            replace(result, vector_gap=2.0 * result.vector_gap)
        )
        == "derived_identity_not_closed"
    )


@pytest.mark.parametrize(
    ("mutation", "expected_status"),
    [
        (
            lambda result: replace(
                result,
                difference_vector=np.zeros_like(result.difference_vector),
            ),
            "derived_identity_not_closed",
        ),
        (
            lambda result: replace(
                result,
                relative_vector_gap=0.5 * result.relative_vector_gap,
            ),
            "derived_identity_not_closed",
        ),
        (
            lambda result: replace(result, evidence_label="relabeled"),
            "source_not_closed",
        ),
        (
            lambda result: replace(
                result,
                nonlinear_vector=np.full_like(
                    result.nonlinear_vector,
                    np.finfo(float).max / 4.0,
                ),
            ),
            "returned_data_not_closed",
        ),
    ],
)
def test_comparison_evidence_status_rejects_stored_diagnostic_tampering(
    mutation,
    expected_status,
):
    result, _, _ = _real_finite_pair()

    assert (
        comparison_module.chapter5_wlc_nonlinear_harmonic_resolvent_evidence_status(
            mutation(result)
        )
        == expected_status
    )


def test_source_resolvent_result_is_frozen_and_vector_read_only():
    result = evaluate_chapter5_wlc_source_resolvent_vector(*_eigensystem())

    with pytest.raises(FrozenInstanceError):
        result.top_two_spacing = 1.0
    assert not result.vector.flags.writeable
    with pytest.raises(ValueError):
        result.vector[0] = 0.0


def test_source_resolvent_rejects_nonfinite_and_nonorthogonal_eigensystems():
    eigenvalues, eigenvectors = _eigensystem()
    with pytest.raises(ValueError, match="finite"):
        evaluate_chapter5_wlc_source_resolvent_vector(
            np.array([eigenvalues[0], np.nan, eigenvalues[2]]),
            eigenvectors,
        )
    with pytest.raises(ValueError, match="orthonormal"):
        evaluate_chapter5_wlc_source_resolvent_vector(
            eigenvalues,
            1.01 * eigenvectors,
        )


def test_pair_rejects_relabelled_matched_localization():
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
    harmonic = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(10.0, 8, 96)

    with pytest.raises(ValueError, match="does not match"):
        compare_chapter5_wlc_nonlinear_harmonic_resolvent(
            propagator,
            nonlinear,
            harmonic,
            matched_localization_parameter=11.0,
        )


def test_nonlinear_harmonic_checker_smoke_truthfully_skips_full_continuation(
    capsys,
):
    status = comparison_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_continuation=SKIPPED/NOT RUN" in output
    assert "status=not_run" in output
    assert "check=passed: smoke validation only" in output
    assert "asymptotic_nonconvergence=OPEN/NOT PROVED" not in output


def test_nonlinear_harmonic_full_checker_uses_authoritative_schedule_and_sources(
    capsys,
):
    refinement, final_sources = _checker_refinement()
    seen_schedule = []
    dependencies = _checker_dependencies(final_sources)
    seen, trial, nonlinear, harmonic, comparison = dependencies

    def refinement_evaluator(schedule):
        seen_schedule.append(schedule)
        return refinement

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=refinement_evaluator,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert seen_schedule == [CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    assert seen_schedule[0] is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    assert seen.nonlinear == final_sources
    assert len(seen.trials) == len(final_sources) == 9
    assert len(seen.harmonic) == len(final_sources)
    assert len(seen.comparisons) == len(final_sources)
    for index, ((persistence_length, degrees), source) in enumerate(
        zip(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE, final_sources)
    ):
        alpha_var = 6.5 + index
        assert seen.trials[index] == (
            source[0],
            pytest.approx(2.0 * persistence_length**0.8),
        )
        assert seen.harmonic[index] == (alpha_var, degrees[-1], 192)
        assert seen.comparisons[index][0] is source[0]
        assert seen.comparisons[index][-1] == alpha_var
    assert sum(line[:1].isdigit() for line in output.splitlines()) == 9


@pytest.mark.parametrize(
    "returned_schedule",
    [
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE[:-1],
        tuple(reversed(CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE)),
    ],
)
def test_nonlinear_harmonic_full_checker_rejects_changed_returned_schedule(
    capsys,
    returned_schedule,
):
    refinement, final_sources = _checker_refinement()
    refinement.schedule = returned_schedule
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_rejects_reordered_returned_rows(capsys):
    refinement, final_sources = _checker_refinement()
    refinement.points = tuple(reversed(refinement.points))
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_rechecks_every_local_certificate(capsys):
    refinement, final_sources = _checker_refinement()
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)
    seen = []

    def evidence_status(result):
        seen.append(result)
        return "derived_identity_not_closed" if len(seen) == 4 else "closed"

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=evidence_status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert len(seen) == 9
    assert any(" derived_identity_not_closed not_converged" in line for line in lines)
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_rechecks_population_source(capsys):
    refinement, final_sources = _checker_refinement()
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)
    seen = []

    def population_status(result):
        seen.append(result)
        return "derived_identity_not_closed" if len(seen) == 3 else "closed"

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=population_status,
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert len(seen) == 9
    assert any(" derived_identity_not_closed closed closed not_converged" in line for line in lines)
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_binds_trial_seed_provenance(capsys):
    refinement, final_sources = _checker_refinement()
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)

    def relabelled_trial(propagator, predicted_localization_parameter):
        result = trial(propagator, predicted_localization_parameter)
        result.predicted_localization_parameter = 2.0 * predicted_localization_parameter
        return result

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=relabelled_trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_rejects_unproven_asymptote_seed(capsys):
    refinement, final_sources = _checker_refinement()
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert "asymptote_status=returned_data_not_closed" in lines
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_binds_quadrature_provenance(capsys):
    refinement, final_sources = _checker_refinement()
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)

    def relabelled_comparison(*args, **kwargs):
        result = comparison(*args, **kwargs)
        result.quadrature_points = 96
        return result

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=relabelled_comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_converged"


def test_nonlinear_harmonic_full_checker_prints_finite_claim_boundary(capsys):
    refinement, final_sources = _checker_refinement()
    _, trial, nonlinear, harmonic, comparison = _checker_dependencies(final_sources)

    status = comparison_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
        asymptote_status_evaluator=lambda result: "closed",
        trial_evaluator=trial,
        nonlinear_evaluator=nonlinear,
        harmonic_evaluator=harmonic,
        comparison_evaluator=comparison,
        population_status_evaluator=lambda result: "closed",
        harmonic_status_evaluator=lambda result: "closed",
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert lines[0] == "mode=full"
    assert lines[1].startswith(
        "lp L alpha_var C kappa_WLC kappa_harm vector_gap relative_gap cosine"
    )
    assert "asymptotic_nonconvergence=OPEN/NOT PROVED" in lines
    assert lines[-1] == (
        "check=passed: nonlinear/harmonic finite endpoint comparison closed"
    )

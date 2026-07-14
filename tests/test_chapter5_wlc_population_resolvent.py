from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_wlc_population_resolvent as resolvent_checker
import chromonic.chapter5_wlc_population_resolvent as resolvent_module
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_population_resolvent import (
    evaluate_chapter5_wlc_population_resolvent_bound,
)


def _source():
    basis = even_legendre_wlc_basis(12, 160)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array(
            [-1.2, 0.11, -0.025, 0.006, -0.001, 0.0002]
        ),
        persistence_length=30.0,
    )
    lambda_effective = propagator.dominant_eigenvalue + 0.2
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    return propagator, population, lambda_effective


def _direct_density_matrix(propagator, lambda_effective):
    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    projections = np.asarray(propagator.eigenvectors[0], dtype=float)
    exponents = eigenvalues - float(lambda_effective)
    _, masses, _ = spectral_geometric_moments(exponents, 1)
    divided = spectral_geometric_divided_difference(exponents, 1)
    normalization = float(np.dot(projections**2, masses))
    return (
        projections[:, None]
        * projections[None, :]
        * divided
        / normalization
    )


def _checker_refinement(
    *,
    schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    root_converged=True,
    tails_normalizable=True,
    physical_crossings=True,
    modal_cutoff_converged=True,
    source_status="wlc_infinite_rigid_refinement_converged",
):
    points = []
    final_sources = []
    for persistence_length, degrees in schedule:
        for maximum_degree in degrees:
            propagator = object()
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
                converged=root_converged,
                transition_direction=(
                    "isotropic_to_nematic"
                    if physical_crossings
                    else "nematic_to_isotropic"
                ),
                result=SimpleNamespace(
                    tails_normalizable=tails_normalizable,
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
    refinement = SimpleNamespace(
        schedule=schedule,
        points=tuple(points),
        finite_roots_converged=root_converged,
        tails_normalizable=tails_normalizable,
        physical_crossings=physical_crossings,
        modal_cutoff_converged=modal_cutoff_converged,
        status=source_status,
    )
    return refinement, final_sources


def _checker_diagnostic(maximum_degree, index, *, status="closed"):
    epsilon = 0.1 / (index + 1)
    kappa = 1.9 + 0.15 * index
    cross_bound = np.sqrt(2.0) * epsilon * np.sqrt(kappa)
    second_bound = np.exp(0.2 / (index + 1)) * epsilon**2 * kappa
    total_bound = np.sqrt(cross_bound**2 + 2.0 * second_bound**2)
    return SimpleNamespace(
        source_state_count=maximum_degree // 2 + 1,
        source_mode_count=maximum_degree // 2 + 1,
        tail_gap=0.2 / (index + 1),
        top_two_even_spacing=2.0,
        epsilon=epsilon,
        dominant_projection_squared=0.7,
        reduced_resolvent_constant=kappa,
        harmonic_resolvent_constant=np.pi**2 / 6.0,
        harmonic_resolvent_ratio=kappa / (np.pi**2 / 6.0),
        cross_frobenius_norm=0.8 * cross_bound,
        cross_frobenius_bound=cross_bound,
        excited_frobenius_norm=0.7 * second_bound,
        second_order_frobenius_bound=second_bound,
        dominant_normalization_defect=-0.6 * second_bound,
        total_frobenius_norm=0.8 * total_bound,
        total_frobenius_bound=total_bound,
        coefficient_remainder_norm=0.03 / (index + 1),
        coefficient_remainder_bound=0.04 / (index + 1),
        trace_defect=1.0e-15,
        population_coefficient_reconstruction_defect=2.0e-15,
        remainder_coefficient_reconstruction_defect=3.0e-15,
        status=status,
    )


def _checker_evaluator(schedule, final_sources, *, local_status="closed"):
    source_to_diagnostic = {}
    for index, ((_, degrees), sources) in enumerate(zip(schedule, final_sources)):
        source_to_diagnostic[sources] = _checker_diagnostic(
            degrees[-1],
            index,
            status=local_status,
        )

    def evaluate(propagator, population, lambda_effective):
        return source_to_diagnostic[(propagator, population, lambda_effective)]

    return evaluate


@pytest.mark.parametrize(
    ("tau", "spacing"),
    [(1.0e-6, 3.0e-6), (0.01, 0.03), (0.2, 0.7), (2.0, 20.0)],
)
def test_dominant_cross_scalar_inequality(tau, spacing):
    count = lambda value: 1.0 / np.expm1(value)
    mass = lambda value: np.exp(value) / np.expm1(value) ** 2
    divided = (count(tau) - count(tau + spacing)) / spacing

    ratio = divided / mass(tau)
    assert ratio <= np.expm1(-tau) / (-spacing) * (1.0 + 2e-12)
    assert ratio <= tau / spacing * (1.0 + 2e-12)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (1.0e-6, 1.0e-6),
        (1.0e-6, 0.1),
        (0.03, 0.7),
        (2.0, 20.0),
        (20.0, 20.0),
    ],
)
def test_excited_divided_difference_scalar_inequality(left, right):
    count = lambda value: 1.0 / np.expm1(value)
    mass = lambda value: np.exp(value) / np.expm1(value) ** 2
    if left == right:
        divided = mass(left)
    else:
        divided = (count(left) - count(right)) / (right - left)

    assert divided <= (1.0 / (left * right)) * (1.0 + 2e-12)


@pytest.mark.parametrize("tau", [1.0e-6, 0.01, 0.2, 2.0, 20.0])
def test_dominant_mass_inverse_scalar_inequality(tau):
    mass = np.exp(tau) / np.expm1(tau) ** 2

    assert 1.0 / mass <= np.exp(tau) * tau**2 * (1.0 + 2e-12)


def test_resolvent_bound_matches_independent_density_matrix_and_blocks():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    density = _direct_density_matrix(propagator, lambda_effective)
    dominant = result.dominant_index
    projector = np.zeros_like(density)
    projector[dominant, dominant] = 1.0
    cross = np.zeros_like(density)
    cross[dominant, :dominant] = density[dominant, :dominant]
    cross[:dominant, dominant] = density[:dominant, dominant]
    excited = np.zeros_like(density)
    excited[:dominant, :dominant] = density[:dominant, :dominant]
    normalization = np.zeros_like(density)
    normalization[dominant, dominant] = density[dominant, dominant] - 1.0

    assert np.allclose(result.population_density_matrix, density, atol=2e-15)
    assert np.allclose(result.cross_block, cross, atol=2e-15)
    assert np.allclose(result.excited_block, excited, atol=2e-15)
    assert result.dominant_normalization_defect == pytest.approx(
        density[dominant, dominant] - 1.0,
        abs=2e-15,
    )
    assert np.vdot(cross, excited) == pytest.approx(0.0, abs=2e-15)
    assert np.vdot(cross, normalization) == pytest.approx(0.0, abs=2e-15)
    assert np.vdot(excited, normalization) == pytest.approx(0.0, abs=2e-15)
    assert np.trace(density) == pytest.approx(1.0, abs=result.identity_budget)
    assert result.cross_frobenius_norm <= (
        result.cross_frobenius_bound + result.bound_allowance
    )
    assert result.excited_frobenius_norm <= (
        result.second_order_frobenius_bound + result.bound_allowance
    )
    assert abs(result.dominant_normalization_defect) <= (
        result.second_order_frobenius_bound + result.bound_allowance
    )
    assert result.total_frobenius_norm <= (
        result.total_frobenius_bound + result.bound_allowance
    )
    assert result.coefficient_remainder_norm <= (
        result.coefficient_remainder_bound + result.bound_allowance
    )
    assert result.status == "closed"


def test_resolvent_coefficient_map_matches_independent_gaunt_contraction():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    transformed = np.array(
        [
            eigenvectors.T @ tensor @ eigenvectors
            for tensor in propagator.basis.gaunt_tensors
        ]
    )
    density = np.asarray(result.population_density_matrix)
    direct = np.einsum("kij,ji->k", transformed, density)
    dominant = transformed[:, result.dominant_index, result.dominant_index]

    assert np.allclose(
        direct,
        population.total_segment_odf_coefficients,
        atol=result.coefficient_budget,
    )
    assert np.allclose(
        result.coefficient_remainder,
        direct - dominant,
        atol=result.coefficient_budget,
    )
    assert result.coefficient_map_norm == pytest.approx(
        np.linalg.norm(transformed.reshape(len(transformed), -1), ord=2),
        rel=2e-15,
    )


def test_resolvent_bound_is_invariant_to_eigenvector_signs():
    propagator, population, lambda_effective = _source()
    baseline = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    signs = np.where(np.arange(len(propagator.eigenvalues)) % 2, -1.0, 1.0)
    flipped = replace(
        propagator,
        eigenvectors=np.asarray(propagator.eigenvectors) * signs[None, :],
    )
    actual = evaluate_chapter5_wlc_population_resolvent_bound(
        flipped,
        population,
        lambda_effective,
    )

    assert actual.reduced_resolvent_constant == pytest.approx(
        baseline.reduced_resolvent_constant,
        rel=2e-15,
    )
    assert actual.total_frobenius_norm == pytest.approx(
        baseline.total_frobenius_norm,
        rel=2e-15,
    )
    assert np.allclose(
        actual.coefficient_remainder,
        baseline.coefficient_remainder,
        atol=2e-15,
    )


def test_resolvent_result_is_frozen_and_arrays_are_read_only():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )

    with pytest.raises(FrozenInstanceError):
        result.tail_gap = 1.0
    for values in (
        result.population_density_matrix,
        result.cross_block,
        result.excited_block,
        result.coefficient_remainder,
    ):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flat[0] = 0.0


def test_resolvent_rejects_same_dimension_population_from_another_field():
    propagator, _, lambda_effective = _source()
    other = evaluate_chapter5_wlc_propagator(
        basis=propagator.basis,
        lengths=np.array([1.0]),
        field_coefficients=0.8 * np.asarray(propagator.field_coefficients),
        persistence_length=propagator.persistence_length,
    )
    other_lambda = other.dominant_eigenvalue + 0.2
    other_population = evaluate_chapter5_wlc_spectral_population(
        other,
        lambda_effective=other_lambda,
        beta=1.0,
        stacking_energy=0.0,
    )

    with pytest.raises(ValueError, match="reconstruction"):
        evaluate_chapter5_wlc_population_resolvent_bound(
            propagator,
            other_population,
            lambda_effective,
        )


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda source: replace(
                source,
                eigenvectors=np.asarray(source.eigenvectors)[:-1],
            ),
            "eigenvectors",
        ),
        (
            lambda source: replace(
                source,
                eigenvalues=np.asarray(source.eigenvalues)[::-1],
            ),
            "ascending",
        ),
        (
            lambda source: replace(
                source,
                eigenvectors=np.asarray(source.eigenvectors) * 1.01,
            ),
            "orthonormal",
        ),
        (
            lambda source: replace(
                source,
                generator=np.asarray(source.generator) + np.triu(np.ones_like(source.generator), 1),
            ),
            "symmetric",
        ),
        (
            lambda source: replace(
                source,
                eigenvectors=np.asarray(source.eigenvectors)
                * np.where(
                    np.arange(len(source.eigenvalues))
                    == len(source.eigenvalues) - 1,
                    0.0,
                    1.0,
                )[None, :],
            ),
            "orthonormal|projection",
        ),
    ],
)
def test_resolvent_rejects_malformed_eigensystem(mutation, match):
    propagator, population, lambda_effective = _source()

    with pytest.raises(ValueError, match=match):
        evaluate_chapter5_wlc_population_resolvent_bound(
            mutation(propagator),
            population,
            lambda_effective,
        )


def test_resolvent_rejects_nonfinite_gaunt_and_population_coefficients():
    propagator, population, lambda_effective = _source()
    gaunt = np.array(propagator.basis.gaunt_tensors, copy=True)
    gaunt[1, 0, 0] = np.nan
    bad_basis = replace(propagator.basis, gaunt_tensors=gaunt)
    bad_propagator = replace(propagator, basis=bad_basis)
    with pytest.raises(ValueError, match="Gaunt"):
        evaluate_chapter5_wlc_population_resolvent_bound(
            bad_propagator,
            population,
            lambda_effective,
        )

    coefficients = np.array(population.total_segment_odf_coefficients, copy=True)
    coefficients[1] = np.inf
    bad_population = replace(
        population,
        total_segment_odf_coefficients=coefficients,
    )
    with pytest.raises(ValueError, match="coefficients"):
        evaluate_chapter5_wlc_population_resolvent_bound(
            propagator,
            bad_population,
            lambda_effective,
        )


def test_resolvent_rejects_nonunit_minimum_length_and_nonnegative_tail():
    propagator, population, lambda_effective = _source()
    with pytest.raises(ValueError, match="minimum_length=1"):
        evaluate_chapter5_wlc_population_resolvent_bound(
            propagator,
            replace(population, minimum_length=2),
            lambda_effective,
        )
    with pytest.raises(ValueError, match="minimum_length=1"):
        evaluate_chapter5_wlc_population_resolvent_bound(
            propagator,
            replace(population, minimum_length=True),
            lambda_effective,
        )
    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter5_wlc_population_resolvent_bound(
            propagator,
            population,
            propagator.dominant_eigenvalue,
        )


def test_resolvent_evidence_status_accepts_only_closed_result():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )

    assert resolvent_module.chapter5_wlc_population_resolvent_evidence_status(
        result
    ) == "closed"


@pytest.mark.parametrize(
    ("field", "replacement", "expected"),
    [
        (
            "cross_frobenius_norm",
            lambda result: result.cross_frobenius_bound
            + 2.0 * result.bound_allowance
            + 1.0,
            "bound_not_closed",
        ),
        (
            "excited_frobenius_norm",
            lambda result: result.second_order_frobenius_bound
            + 2.0 * result.bound_allowance
            + 1.0,
            "bound_not_closed",
        ),
        (
            "dominant_normalization_defect",
            lambda result: result.second_order_frobenius_bound
            + 2.0 * result.bound_allowance
            + 1.0,
            "bound_not_closed",
        ),
        (
            "total_frobenius_norm",
            lambda result: result.total_frobenius_bound
            + 2.0 * result.bound_allowance
            + 1.0,
            "bound_not_closed",
        ),
        (
            "coefficient_remainder_norm",
            lambda result: result.coefficient_remainder_bound
            + 2.0 * result.bound_allowance
            + 1.0,
            "bound_not_closed",
        ),
        (
            "trace_defect",
            lambda result: result.identity_budget + 1.0,
            "reconstruction_not_closed",
        ),
        (
            "population_coefficient_reconstruction_defect",
            lambda result: result.coefficient_budget + 1.0,
            "reconstruction_not_closed",
        ),
        (
            "reduced_resolvent_constant",
            lambda result: np.nan,
            "nonfinite",
        ),
    ],
)
def test_resolvent_evidence_status_fails_closed(
    field,
    replacement,
    expected,
):
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    bad = replace(result, **{field: replacement(result)})

    assert (
        resolvent_module.chapter5_wlc_population_resolvent_evidence_status(bad)
        == expected
    )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("epsilon", lambda result: 1.1 * result.epsilon),
        (
            "harmonic_resolvent_constant",
            lambda result: 1.1 * result.harmonic_resolvent_constant,
        ),
        (
            "harmonic_resolvent_ratio",
            lambda result: 1.1 * result.harmonic_resolvent_ratio,
        ),
        (
            "cross_frobenius_bound",
            lambda result: 1.1 * result.cross_frobenius_bound,
        ),
        (
            "second_order_frobenius_bound",
            lambda result: 1.1 * result.second_order_frobenius_bound,
        ),
        (
            "total_frobenius_bound",
            lambda result: 1.1 * result.total_frobenius_bound,
        ),
        (
            "coefficient_remainder_bound",
            lambda result: 1.1 * result.coefficient_remainder_bound,
        ),
    ],
)
def test_resolvent_evidence_status_recomputes_derived_bound_identities(
    field,
    replacement,
):
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )

    assert resolvent_module.chapter5_wlc_population_resolvent_evidence_status(
        replace(result, **{field: replacement(result)})
    ) == "derived_identity_not_closed"


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        (
            "population_density_matrix",
            lambda result: np.zeros_like(result.population_density_matrix),
        ),
        ("cross_block", lambda result: np.zeros_like(result.cross_block)),
        ("excited_block", lambda result: np.zeros_like(result.excited_block)),
        (
            "coefficient_remainder",
            lambda result: np.zeros_like(result.coefficient_remainder),
        ),
    ],
)
def test_resolvent_evidence_status_recomputes_returned_array_diagnostics(
    field,
    replacement,
):
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )

    assert resolvent_module.chapter5_wlc_population_resolvent_evidence_status(
        replace(result, **{field: replacement(result)})
    ) == "returned_data_not_closed"


def test_resolvent_evidence_status_rejects_finite_arrays_with_overflowing_norm():
    propagator, population, lambda_effective = _source()
    result = evaluate_chapter5_wlc_population_resolvent_bound(
        propagator,
        population,
        lambda_effective,
    )
    huge = np.full_like(
        result.population_density_matrix,
        np.finfo(float).max / 4.0,
    )

    assert resolvent_module.chapter5_wlc_population_resolvent_evidence_status(
        replace(result, population_density_matrix=huge)
    ) == "returned_data_not_closed"


def test_population_resolvent_smoke_checker_truthfully_skips_full_continuation(
    capsys,
):
    status = resolvent_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_continuation=SKIPPED/NOT RUN" in output
    assert "status=not_run" in output
    assert "check=passed: smoke validation only" in output
    assert "endpoint evidence" not in output


def test_population_resolvent_full_checker_uses_authoritative_schedule_object(
    capsys,
):
    refinement, final_sources = _checker_refinement()
    seen = []

    def refinement_evaluator(schedule):
        seen.append(schedule)
        return refinement

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=refinement_evaluator,
        resolvent_evaluator=_checker_evaluator(
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
            final_sources,
        ),
        evidence_status_evaluator=lambda result: result.status,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert seen == [CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    assert seen[0] is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    assert sum(line[:1].isdigit() for line in output.splitlines()) == 9


def test_population_resolvent_full_checker_uses_each_endpoint_sources(capsys):
    refinement, final_sources = _checker_refinement()
    base = _checker_evaluator(
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
        final_sources,
    )
    seen = []

    def recording_evaluator(propagator, population, lambda_effective):
        seen.append((propagator, population, lambda_effective))
        return base(propagator, population, lambda_effective)

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=recording_evaluator,
        evidence_status_evaluator=lambda result: result.status,
    )
    capsys.readouterr()

    assert status == 0
    assert seen == final_sources


def test_population_resolvent_full_checker_rejects_truncated_schedule(capsys):
    truncated = CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE[:-1]
    refinement, final_sources = _checker_refinement(schedule=truncated)

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=_checker_evaluator(truncated, final_sources),
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_converged"


def test_population_resolvent_source_failure_precedes_local_failure(capsys):
    source_status = "wlc_infinite_rigid_tail_non_normalizable"
    refinement, final_sources = _checker_refinement(
        tails_normalizable=False,
        source_status=source_status,
    )

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=_checker_evaluator(
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
            final_sources,
            local_status="bound_not_closed",
        ),
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert any(
        line.endswith(
            f" {source_status} bound_not_closed bound_not_closed not_converged"
        )
        for line in lines
    )
    assert lines[-2] == f"source_status={source_status}"
    assert lines[-1] == "check=failed: status=not_converged"


def test_population_resolvent_full_checker_requires_closed_source_status(capsys):
    source_status = "wlc_infinite_rigid_root_not_converged"
    refinement, final_sources = _checker_refinement(source_status=source_status)

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=_checker_evaluator(
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
            final_sources,
        ),
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-2] == f"source_status={source_status}"
    assert lines[-1] == "check=failed: status=not_converged"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda root: setattr(root, "converged", False),
        lambda root: setattr(root.result, "tails_normalizable", False),
        lambda root: setattr(
            root,
            "transition_direction",
            "nematic_to_isotropic",
        ),
    ],
)
def test_population_resolvent_full_checker_requires_each_endpoint_source_flag(
    capsys,
    mutation,
):
    refinement, final_sources = _checker_refinement()
    mutation(refinement.points[1].root)

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=_checker_evaluator(
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
            final_sources,
        ),
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert any(line.startswith("10 20 ") and line.endswith(" not_converged") for line in lines)
    assert lines[-1] == "check=failed: status=not_converged"


def test_population_resolvent_full_checker_rechecks_local_evidence(capsys):
    refinement, final_sources = _checker_refinement()
    evaluator = _checker_evaluator(
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
        final_sources,
    )
    seen = []

    def evidence_status(result):
        seen.append(result)
        if len(seen) == 4:
            return "reconstruction_not_closed"
        return "closed"

    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=evaluator,
        evidence_status_evaluator=evidence_status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert len(seen) == 9
    assert any(" reconstruction_not_closed not_converged" in line for line in lines)
    assert lines[-1] == "check=failed: status=not_converged"


def test_population_resolvent_full_checker_prints_certificate_not_limit_claim(
    capsys,
):
    refinement, final_sources = _checker_refinement()
    status = resolvent_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        resolvent_evaluator=_checker_evaluator(
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
            final_sources,
        ),
        evidence_status_evaluator=lambda result: result.status,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert lines[0] == "mode=full"
    assert lines[1].startswith("lp L tau g epsilon p_d2 kappa_R harmonic_ratio")
    assert any(line.startswith("harmonic_constant=1.644934") for line in lines)
    assert any(line.startswith("kappa_endpoint_range=1.9 3.1") for line in lines)
    assert "uniform_kappa_control=OPEN/NOT PROVED" in lines
    assert lines[-1] == "check=passed: population resolvent bound closed"

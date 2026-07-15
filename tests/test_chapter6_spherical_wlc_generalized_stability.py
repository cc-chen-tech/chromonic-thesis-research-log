from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import (
    check_chapter6_spherical_wlc_generalized_stability as generalized_checker,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic import chapter6_spherical_wlc as spherical_wlc
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    classify_chapter6_spherical_wlc_competing_roots,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
    evaluate_chapter6_spherical_wlc_terminal_curvature,
)


@pytest.fixture(scope="module")
def degree_four_stability():
    basis = chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )
    competition = classify_chapter6_spherical_wlc_competing_roots(
        basis=basis,
        molecular_density=2.26104370,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        candidates.append(
            (
                float(np.linalg.norm(state.field_coefficients[orders != 0])),
                index,
            )
        )
    aligned_index = min(candidates)[1]
    return evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        competition.roots[aligned_index].result,
        perturbation_size=2e-4,
    )


def test_generalized_stability_whitens_positive_susceptibility(
    degree_four_stability,
):
    result = evaluate_chapter6_spherical_wlc_generalized_stability(
        degree_four_stability,
    )

    assert np.min(result.susceptibility_eigenvalues) > 0.0
    assert result.susceptibility_symmetry_error < 1e-6
    assert result.susceptibility_reconstruction_error < 2e-12
    assert result.generalized_reconstruction_error < 2e-10
    assert result.generalized_goldstone_subspace_overlap > 1.0 - 5e-7
    assert np.max(np.abs(result.generalized_goldstone_curvatures)) < 5e-5
    assert np.max(result.generalized_goldstone_residuals) < 5e-5
    assert result.minimum_physical_curvature > 1.0
    assert result.locally_stable
    assert result.status == "spherical_wlc_generalized_stability_closed"
    assert not result.susceptibility_metric.flags.writeable
    assert not result.whitened_hessian.flags.writeable
    assert not result.physical_generalized_eigenvalues.flags.writeable


def test_generalized_stability_rejects_invalid_inputs(degree_four_stability):
    with pytest.raises(TypeError, match="stability"):
        evaluate_chapter6_spherical_wlc_generalized_stability(object())
    with pytest.raises(ValueError, match="tolerances"):
        evaluate_chapter6_spherical_wlc_generalized_stability(
            degree_four_stability,
            susceptibility_tolerance=0.0,
        )


def test_generalized_stability_rejects_nonpositive_susceptibility(
    degree_four_stability,
):
    certificate = degree_four_stability.reduced_hessian
    fake_certificate = replace(
        certificate,
        segment_response=np.eye(len(certificate.segment_response)),
    )
    fake_stability = replace(
        degree_four_stability,
        reduced_hessian=fake_certificate,
    )

    with pytest.raises(ValueError, match="positive definite"):
        evaluate_chapter6_spherical_wlc_generalized_stability(fake_stability)


def test_generalized_stability_preserves_negative_physical_mode(
    degree_four_stability,
):
    certificate = degree_four_stability.reduced_hessian
    dimension = len(certificate.segment_response)
    tangents = np.asarray(degree_four_stability.goldstone_tangents)
    tangent_projector = tangents.T @ tangents
    physical_projector = np.eye(dimension) - tangent_projector
    physical_basis = np.linalg.qr(tangents.T, mode="complete")[0][:, 2:]
    negative_direction = physical_basis[:, 0]
    hessian = (
        physical_projector
        - 1.25 * np.outer(negative_direction, negative_direction)
    )
    fake_certificate = replace(
        certificate,
        segment_response=-np.eye(dimension),
        reduced_hessian=hessian,
        eigenvalues=np.linalg.eigvalsh(hessian),
    )
    fake_stability = replace(
        degree_four_stability,
        reduced_hessian=fake_certificate,
    )

    result = evaluate_chapter6_spherical_wlc_generalized_stability(
        fake_stability,
        curvature_tolerance=0.0,
    )

    assert result.minimum_physical_curvature == pytest.approx(-0.25)
    assert not result.locally_stable
    assert result.status == "spherical_wlc_generalized_stability_not_closed"


def test_generalized_stability_rejects_dependent_rotation_tangents(
    degree_four_stability,
):
    dependent = np.repeat(
        degree_four_stability.goldstone_tangents[:1],
        2,
        axis=0,
    )
    fake_stability = replace(
        degree_four_stability,
        goldstone_tangents=dependent,
    )

    with pytest.raises(ValueError, match="independent"):
        evaluate_chapter6_spherical_wlc_generalized_stability(fake_stability)


def test_terminal_curvature_matches_complete_hessian(degree_four_stability):
    certificate = degree_four_stability.reduced_hessian
    source = certificate.source
    terminal = evaluate_chapter6_spherical_wlc_terminal_curvature(
        source,
        perturbation_size=2e-4,
    )
    orders = source.state.basis.mode_orders[1:]
    indices = np.array(
        [
            np.flatnonzero(orders == -4)[0],
            np.flatnonzero(orders == 4)[0],
        ]
    )

    assert terminal.maximum_degree == 4
    assert terminal.signed_orders == (-4, 4)
    assert np.array_equal(terminal.field_indices, indices)
    assert np.allclose(
        terminal.segment_responses,
        np.diag(certificate.segment_response)[indices],
        rtol=0.0,
        atol=2e-10,
    )
    assert np.allclose(
        terminal.residual_responses,
        np.diag(certificate.residual_jacobian)[indices],
        rtol=0.0,
        atol=2e-10,
    )
    assert np.allclose(
        terminal.raw_curvatures,
        np.diag(certificate.reduced_hessian)[indices],
        rtol=0.0,
        atol=2e-10,
    )
    assert np.all(terminal.segment_responses < 0.0)
    assert np.all(terminal.raw_curvatures > 0.0)
    assert np.allclose(terminal.density_ratios, 1.0, atol=0.03)
    assert terminal.segment_pair_error < 1e-8
    assert terminal.normalized_pair_error < 1e-8
    assert terminal.status == "spherical_wlc_terminal_curvature_evaluated"
    assert not terminal.field_indices.flags.writeable
    assert not terminal.segment_responses.flags.writeable
    assert not terminal.raw_curvatures.flags.writeable


def test_terminal_curvature_is_centered_step_stable(degree_four_stability):
    source = degree_four_stability.reduced_hessian.source
    coarse = evaluate_chapter6_spherical_wlc_terminal_curvature(source, 2e-4)
    fine = evaluate_chapter6_spherical_wlc_terminal_curvature(source, 1e-4)

    assert np.max(
        np.abs(coarse.segment_responses - fine.segment_responses)
    ) < 2e-7
    assert np.max(
        np.abs(coarse.raw_curvatures - fine.raw_curvatures)
    ) < 2e-6
    assert np.max(
        np.abs(coarse.normalized_curvatures - fine.normalized_curvatures)
    ) < 2e-6


def test_terminal_curvature_rejects_invalid_sources(degree_four_stability):
    source = degree_four_stability.reduced_hessian.source
    isotropic_state = replace(source.state, second_rank_order_norm=0.0)
    isotropic = replace(source, state=isotropic_state)
    orders = source.state.basis.mode_orders[1:]
    rotated_field = np.array(source.state.field_coefficients, copy=True)
    rotated_field[np.flatnonzero(orders != 0)[0]] = 1e-3
    rotated = replace(
        source,
        state=replace(source.state, field_coefficients=rotated_field),
    )

    with pytest.raises(TypeError, match="residual"):
        evaluate_chapter6_spherical_wlc_terminal_curvature(object())
    with pytest.raises(ValueError, match="perturbation"):
        evaluate_chapter6_spherical_wlc_terminal_curvature(
            source,
            perturbation_size=0.0,
        )
    with pytest.raises(ValueError, match="ordered"):
        evaluate_chapter6_spherical_wlc_terminal_curvature(isotropic)
    with pytest.raises(ValueError, match="axisymmetric"):
        evaluate_chapter6_spherical_wlc_terminal_curvature(rotated)


def test_terminal_curvature_fails_when_activity_does_not_close(
    degree_four_stability,
    monkeypatch,
):
    source = degree_four_stability.reduced_hessian.source
    original = spherical_wlc.evaluate_chapter6_spherical_wlc_reduced_state
    calls = 0

    def evaluator(**arguments):
        nonlocal calls
        calls += 1
        result = original(**arguments)
        if calls == 1:
            return replace(result, activity_closed=False)
        return result

    monkeypatch.setattr(
        spherical_wlc,
        "evaluate_chapter6_spherical_wlc_reduced_state",
        evaluator,
    )

    with pytest.raises(ValueError, match="activity"):
        evaluate_chapter6_spherical_wlc_terminal_curvature(source)


def _fake_generalized_row(config, **overrides):
    values = dict(
        maximum_degree=config.maximum_degree,
        polar_points=config.polar_points,
        azimuth_points=config.azimuth_points,
        full_spectrum=config.full_spectrum,
        isotropic_density=config.reference_isotropic_density,
        nematic_density=config.reference_nematic_density,
        order_parameter=0.7,
        tail_enrichment_exponent=0.2,
        tails_normalizable=True,
        pressure_residual=1e-10,
        multiplier_residual=1e-12,
        full_sphere_residual=1e-11,
        susceptibility_positive=True,
        susceptibility_minimum=0.01 if config.full_spectrum else float("nan"),
        susceptibility_condition_number=(
            100.0 if config.full_spectrum else float("nan")
        ),
        susceptibility_symmetry_error=(
            1e-8 if config.full_spectrum else float("nan")
        ),
        susceptibility_symmetry_contracts=True,
        minimum_physical_curvature=(
            2.0 if config.full_spectrum else float("nan")
        ),
        coarse_terminal_segment_response=-0.01,
        coarse_terminal_raw_curvature=0.02,
        coarse_terminal_normalized_curvature=2.0,
        coarse_terminal_density_ratio=0.9999,
        terminal_segment_response=-0.01,
        terminal_raw_curvature=0.02,
        terminal_normalized_curvature=2.0,
        terminal_density_ratio=0.9999,
        terminal_signs_valid=True,
        terminal_pair_error=1e-8,
        terminal_step_difference=1e-6,
        dense_directional_error=(1e-8 if config.full_spectrum else float("nan")),
        generalized_step_difference=(
            1e-6 if config.full_spectrum else float("nan")
        ),
        scaled_raw_curvature=2.0,
        scaled_segment_response=1.0,
        phase_closed=True,
        status="closed",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_generalized_checker_binds_full_and_terminal_schedules(capsys):
    calls = []

    def evaluator(config):
        calls.append(config)
        return _fake_generalized_row(config)

    status = generalized_checker.main(
        ["--mode", "full"],
        row_evaluator=evaluator,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert tuple(config.maximum_degree for config in calls) == (4, 8, 12, 16, 20)
    assert tuple(
        config.maximum_degree for config in calls if config.full_spectrum
    ) == (4, 8, 12)
    assert tuple(
        (config.maximum_degree, config.polar_points, config.azimuth_points)
        for config in calls[-2:]
    ) == ((16, 40, 128), (20, 48, 160))
    assert sum(line.startswith("row ") for line in output.splitlines()) == 5
    assert "continuum_full_sphere_coercivity=OPEN/NOT PROVED" in output
    assert "a_coarse H_coarse kappa_coarse ratio_coarse" in output
    assert output.splitlines()[-1] == (
        "check=passed: generalized spectra and terminal continuation closed"
    )


@pytest.mark.parametrize(
    ("overrides",),
    [
        ({"phase_closed": False},),
        ({"susceptibility_positive": False},),
        ({"susceptibility_symmetry_contracts": False},),
        ({"minimum_physical_curvature": -1e-4},),
        ({"terminal_signs_valid": False},),
        ({"terminal_pair_error": 1e-4},),
        ({"terminal_step_difference": 1e-3},),
        ({"tail_enrichment_exponent": 0.0},),
        ({"terminal_density_ratio": 0.0},),
    ],
)
def test_generalized_checker_fails_closed(overrides, capsys):
    def evaluator(config):
        if config.maximum_degree == 8:
            return _fake_generalized_row(config, **overrides)
        return _fake_generalized_row(config)

    status = generalized_checker.main(
        ["--mode", "full"],
        row_evaluator=evaluator,
    )
    output = capsys.readouterr().out

    assert status == 1
    assert output.splitlines()[-1] == (
        "check=failed: generalized WLC stability did not close"
    )
    assert "failed_gate L=8" in output


def test_generalized_checker_rejects_endpoint_far_from_one(capsys):
    def evaluator(config):
        return _fake_generalized_row(
            config,
            coarse_terminal_density_ratio=0.5,
            terminal_density_ratio=0.5,
        )

    status = generalized_checker.main(
        ["--mode", "full"],
        row_evaluator=evaluator,
    )
    output = capsys.readouterr().out

    assert status == 1
    assert "terminal_density_ratio_endpoint_close=false" in output
    assert output.splitlines()[-1] == (
        "check=failed: generalized WLC stability did not close"
    )


def test_generalized_checker_smoke_is_truthful(capsys):
    calls = []

    def evaluator(config):
        calls.append(config)
        return _fake_generalized_row(config)

    status = generalized_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    )
    output = capsys.readouterr().out

    assert status == 0
    assert tuple(config.maximum_degree for config in calls) == (4,)
    assert "high_degree_terminal_continuation=SKIPPED/NOT RUN" in output
    assert output.splitlines()[-1] == "check=passed: smoke validation only"


def test_authoritative_checker_pads_previous_axial_field(monkeypatch):
    calls = []

    def evaluator(config, *, initial_field_coefficients=None):
        calls.append(
            None
            if initial_field_coefficients is None
            else np.array(initial_field_coefficients, copy=True)
        )
        next_field = np.arange(config.maximum_degree // 2, dtype=float)
        return _fake_generalized_row(config), next_field

    monkeypatch.setattr(
        generalized_checker,
        "_evaluate_authoritative_row",
        evaluator,
    )
    continuation = generalized_checker._AuthoritativeRowEvaluator()

    rows = tuple(
        continuation(config)
        for config in generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[:3]
    )

    assert all(row.status == "closed" for row in rows)
    assert calls[0] is None
    assert np.array_equal(calls[1], np.array([0.0, 1.0, 0.0, 0.0]))
    assert np.array_equal(
        calls[2],
        np.array([0.0, 1.0, 2.0, 3.0, 0.0, 0.0]),
    )


def test_authoritative_checker_stops_after_failed_continuation(monkeypatch):
    calls = []

    def evaluator(config, *, initial_field_coefficients=None):
        calls.append(config.maximum_degree)
        return (
            _fake_generalized_row(config, terminal_raw_curvature=-1.0),
            np.zeros(config.maximum_degree // 2),
        )

    monkeypatch.setattr(
        generalized_checker,
        "_evaluate_authoritative_row",
        evaluator,
    )
    continuation = generalized_checker._AuthoritativeRowEvaluator()
    first = continuation(
        generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[0]
    )
    second = continuation(
        generalized_checker.CHAPTER6_WLC_GENERALIZED_REFINEMENT[1]
    )

    assert first.status == "closed"
    assert not generalized_checker._row_closed(first)
    assert second.status == "not_run_after_failed_continuation"
    assert calls == [4]

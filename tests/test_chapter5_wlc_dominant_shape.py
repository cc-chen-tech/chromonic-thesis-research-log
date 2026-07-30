from dataclasses import FrozenInstanceError, replace
from decimal import Context, Decimal, ROUND_FLOOR
from types import SimpleNamespace

import numpy as np
import pytest

import chromonic.chapter5_wlc_dominant_shape as dominant_shape_module
from scripts import check_chapter5_wlc_dominant_shape as shape_checker
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_dominant_shape import (
    evaluate_chapter5_wlc_dominant_shape_bound,
    evaluate_chapter5_wlc_harmonic_trial,
    evaluate_chapter5_wlc_spectral_angle_bound,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)


@pytest.fixture(scope="module")
def real_propagator():
    basis = even_legendre_wlc_basis(12, 160)
    return evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.2, 0.11, -0.025, 0.006, -0.001, 0.0002]),
        persistence_length=30.0,
    )


def _project_trial(basis, alpha):
    theta = np.arccos(basis.grid.nodes)
    values = np.exp(-0.5 * alpha * theta**2)
    coefficients = np.einsum(
        "ij,j->i",
        basis.basis_values,
        basis.grid.weights * values,
        optimize=False,
    )
    coefficients /= np.linalg.norm(coefficients)
    if coefficients[0] < 0.0:
        coefficients = -coefficients
    return coefficients


def _rayleigh(generator, coefficients):
    return float(
        np.einsum(
            "i,ij,j->",
            coefficients,
            generator,
            coefficients,
            optimize=False,
        )
    )


def test_harmonic_trial_is_normalized_readonly_and_variationally_interior(
    real_propagator,
):
    predicted_alpha = 20.0
    result = evaluate_chapter5_wlc_harmonic_trial(
        real_propagator,
        predicted_localization_parameter=predicted_alpha,
    )

    assert result.source_state_count == len(real_propagator.eigenvalues)
    assert result.predicted_localization_parameter == predicted_alpha
    assert result.initial_log_alpha_lower == pytest.approx(np.log(5.0))
    assert result.initial_log_alpha_upper == pytest.approx(np.log(80.0))
    assert result.initial_log_alpha_lower < result.log_localization_parameter
    assert result.log_localization_parameter < result.initial_log_alpha_upper
    assert result.final_log_alpha_lower < result.log_localization_parameter
    assert result.log_localization_parameter < result.final_log_alpha_upper
    assert result.final_log_bracket_width < 1.0e-12
    assert result.endpoint_log_margin > 0.1
    assert result.search_iterations == 96
    assert result.variational_interior
    assert result.trial_coefficients[0] >= 0.0
    assert np.linalg.norm(result.trial_coefficients) == pytest.approx(
        1.0,
        abs=result.angle.normalization_budget,
    )
    assert not result.trial_coefficients.flags.writeable
    with pytest.raises(ValueError):
        result.trial_coefficients[0] = 0.0
    with pytest.raises(FrozenInstanceError):
        result.localization_parameter = 1.0
    assert result.status == "closed"


def test_harmonic_trial_maximizes_rayleigh_against_independent_dense_scan(
    real_propagator,
):
    result = evaluate_chapter5_wlc_harmonic_trial(
        real_propagator,
        predicted_localization_parameter=20.0,
    )
    samples = np.linspace(
        result.initial_log_alpha_lower,
        result.initial_log_alpha_upper,
        2001,
    )
    dense_scores = np.array(
        [
            _rayleigh(
                real_propagator.generator,
                _project_trial(real_propagator.basis, np.exp(sample)),
            )
            for sample in samples
        ]
    )

    assert result.angle.rayleigh_quotient >= np.max(dense_scores) - 1.0e-10
    assert result.endpoint_rayleigh_margin > 0.0
    assert result.localization_parameter == pytest.approx(
        np.exp(result.log_localization_parameter),
        rel=2e-15,
    )


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan, True])
def test_harmonic_trial_rejects_invalid_predicted_width(real_propagator, value):
    with pytest.raises((TypeError, ValueError), match="predicted.*positive"):
        evaluate_chapter5_wlc_harmonic_trial(
            real_propagator,
            predicted_localization_parameter=value,
        )


@pytest.mark.parametrize("iterations", [True, 0, 15, 513, 12.5])
def test_harmonic_trial_rejects_invalid_iteration_controls(
    real_propagator,
    iterations,
):
    with pytest.raises((TypeError, ValueError), match="search_iterations"):
        evaluate_chapter5_wlc_harmonic_trial(
            real_propagator,
            predicted_localization_parameter=20.0,
            search_iterations=iterations,
        )


def test_two_state_rayleigh_defect_bound_is_exact():
    eigenvalues = np.array([-0.7, 1.3])
    generator = np.diag(eigenvalues)
    theta = 0.23
    trial = np.array([np.sin(theta), np.cos(theta)])

    result = evaluate_chapter5_wlc_spectral_angle_bound(generator, trial)

    assert result.actual_principal_angle_sine == pytest.approx(
        np.sin(theta),
        rel=2e-15,
    )
    assert result.rayleigh_defect_sine_bound == pytest.approx(
        np.sin(theta),
        abs=20.0 * result.spectral_budget,
    )
    assert result.rayleigh_defect_sine_bound <= (
        result.residual_sine_bound + result.temple_ordering_allowance
    )
    assert result.selected_sine_bound == result.rayleigh_defect_sine_bound
    assert result.status == "closed"


def test_multistate_rayleigh_defect_bound_is_strict_and_temple_ordered():
    eigenvalues = np.array([-4.0, 0.5, 1.7])
    generator = np.diag(eigenvalues)
    trial = np.array([0.08, 0.17, np.sqrt(1.0 - 0.08**2 - 0.17**2)])

    result = evaluate_chapter5_wlc_spectral_angle_bound(generator, trial)

    assert result.actual_principal_angle_sine < (
        result.rayleigh_defect_sine_bound
    )
    assert result.rayleigh_defect_sine_bound < result.residual_sine_bound
    assert result.temple_ordering_defect <= result.temple_ordering_allowance
    assert result.selected_sine_bound == result.rayleigh_defect_sine_bound


def test_real_harmonic_trial_bounds_sign_invariant_actual_angle(real_propagator):
    result = evaluate_chapter5_wlc_harmonic_trial(
        real_propagator,
        predicted_localization_parameter=20.0,
    )
    dominant = real_propagator.eigenvectors[:, -1]
    overlap = abs(float(np.dot(result.trial_coefficients, dominant)))
    actual = np.sqrt(max(0.0, 1.0 - overlap**2))

    assert result.angle.actual_principal_angle_sine == pytest.approx(
        actual,
        rel=2e-14,
    )
    assert actual <= result.angle.rayleigh_defect_sine_bound
    assert actual <= result.angle.residual_sine_bound
    assert result.angle.selected_sine_bound < 0.2


def test_spectral_angle_bound_rejects_unresolved_or_malformed_sources():
    with pytest.raises(ValueError, match="symmetric"):
        evaluate_chapter5_wlc_spectral_angle_bound(
            np.array([[1.0, 2.0], [0.0, 1.0]]),
            np.array([0.0, 1.0]),
        )
    with pytest.raises(ValueError, match="dominant.*gap"):
        evaluate_chapter5_wlc_spectral_angle_bound(
            np.eye(2),
            np.array([0.0, 1.0]),
        )
    with pytest.raises(ValueError, match="trial.*shape"):
        evaluate_chapter5_wlc_spectral_angle_bound(
            np.diag([0.0, 1.0]),
            np.array([0.0, 0.0, 1.0]),
        )
    with pytest.raises(ValueError, match="trial.*normalized"):
        evaluate_chapter5_wlc_spectral_angle_bound(
            np.diag([0.0, 1.0]),
            np.array([0.0, 2.0]),
        )


@pytest.fixture(scope="module")
def real_shape_bound(real_propagator):
    return evaluate_chapter5_wlc_dominant_shape_bound(
        real_propagator,
        predicted_localization_parameter=20.0,
    )


def test_dominant_shape_uses_exact_product_support_through_twice_the_cutoff(
    real_propagator,
    real_shape_bound,
):
    result = real_shape_bound
    source_degree = real_propagator.basis.maximum_degree
    expected_output_count = source_degree + 1

    assert result.source_maximum_degree == source_degree
    assert result.analysis_maximum_degree == 2 * source_degree
    assert result.source_state_count == len(real_propagator.basis.degrees)
    assert result.output_mode_count == expected_output_count
    assert np.array_equal(
        result.analysis_degrees,
        np.arange(0, 2 * source_degree + 1, 2),
    )
    for values in (
        result.trial_density_coefficients,
        result.dominant_density_coefficients,
        result.heat_kernel_coefficients,
    ):
        assert values.shape == (expected_output_count,)
        assert not values.flags.writeable


def test_density_coefficients_match_independent_direct_quadrature(
    real_propagator,
    real_shape_bound,
):
    result = real_shape_bound
    analysis = even_legendre_wlc_basis(
        result.analysis_maximum_degree,
        max(len(real_propagator.basis.grid.nodes), result.analysis_maximum_degree + 1),
    )
    state_count = result.source_state_count
    source_values = analysis.basis_values[:state_count]
    trial_values = np.einsum(
        "i,ij->j",
        result.trial.trial_coefficients,
        source_values,
        optimize=False,
    )
    dominant = real_propagator.eigenvectors[:, -1]
    dominant_values = np.einsum(
        "i,ij->j",
        dominant,
        source_values,
        optimize=False,
    )
    trial_direct = np.einsum(
        "ij,j->i",
        analysis.basis_values,
        analysis.grid.weights * trial_values**2,
        optimize=False,
    )
    dominant_direct = np.einsum(
        "ij,j->i",
        analysis.basis_values,
        analysis.grid.weights * dominant_values**2,
        optimize=False,
    )

    assert np.allclose(
        result.trial_density_coefficients,
        trial_direct,
        rtol=0.0,
        atol=result.coefficient_budget,
    )
    assert np.allclose(
        result.dominant_density_coefficients,
        dominant_direct,
        rtol=0.0,
        atol=result.coefficient_budget,
    )
    assert result.trial_p0_defect <= result.coefficient_budget
    assert result.dominant_p0_defect <= result.coefficient_budget
    assert result.heat_p0_defect == 0.0
    assert result.t0_identity_defect <= result.t0_budget


def test_random_normalized_amplitudes_match_exact_two_l_product_support(
    real_propagator,
):
    source_degree = real_propagator.basis.maximum_degree
    analysis = even_legendre_wlc_basis(2 * source_degree, 2 * source_degree + 1)
    state_count = len(real_propagator.basis.degrees)
    source_values = analysis.basis_values[:state_count]
    tensors = analysis.gaunt_tensors[:, :state_count, :state_count]
    rng = np.random.default_rng(20260715)

    for _ in range(20):
        amplitude = rng.normal(size=state_count)
        amplitude /= np.linalg.norm(amplitude)
        coefficients = np.einsum("i,kij,j->k", amplitude, tensors, amplitude)
        values = np.einsum(
            "i,ij->j",
            amplitude,
            source_values,
            optimize=False,
        )
        direct = np.einsum(
            "ij,j->i",
            analysis.basis_values,
            analysis.grid.weights * values**2,
            optimize=False,
        )

        assert coefficients[0] == pytest.approx(1.0, abs=2.0e-12)
        assert np.allclose(coefficients, direct, rtol=0.0, atol=2.0e-12)


def test_density_has_zero_exact_polynomial_mode_above_twice_the_cutoff(
    real_propagator,
    real_shape_bound,
):
    source_degree = real_propagator.basis.maximum_degree
    extended = even_legendre_wlc_basis(
        2 * source_degree + 2,
        max(len(real_propagator.basis.grid.nodes), 2 * source_degree + 4),
    )
    state_count = real_shape_bound.source_state_count
    next_tensor = extended.gaunt_tensors[-1, :state_count, :state_count]
    trial = real_shape_bound.trial.trial_coefficients
    dominant = real_propagator.eigenvectors[:, -1]

    assert abs(float(trial @ (next_tensor @ trial))) <= (
        real_shape_bound.coefficient_budget
    )
    assert abs(float(dominant @ (next_tensor @ dominant))) <= (
        real_shape_bound.coefficient_budget
    )


def test_reported_map_norms_dominate_independent_random_probes(
    real_propagator,
    real_shape_bound,
):
    result = real_shape_bound
    analysis = even_legendre_wlc_basis(
        result.analysis_maximum_degree,
        max(len(real_propagator.basis.grid.nodes), result.analysis_maximum_degree + 1),
    )
    n = result.source_state_count
    tensors = analysis.gaunt_tensors[:, :n, :n]
    q = result.trial.trial_coefficients
    projector = np.eye(n) - np.outer(q, q)
    rng = np.random.default_rng(20260714)
    global_probes = []
    tangent_probes = []
    for _ in range(1000):
        matrix = rng.normal(size=(n, n))
        matrix /= np.linalg.norm(matrix)
        global_probes.append(
            np.linalg.norm(np.einsum("kij,ij->k", tensors, matrix))
        )
        direction = projector @ rng.normal(size=n)
        direction /= np.linalg.norm(direction)
        tangent_probes.append(
            np.linalg.norm(np.einsum("i,kij,j->k", q, tensors, direction))
        )

    assert max(global_probes) <= (
        result.global_map_norm + result.operator_budget
    )
    assert max(tangent_probes) <= (
        result.tangent_map_norm + result.operator_budget
    )


def test_tangent_and_global_odf_bounds_cover_the_measured_density_difference(
    real_shape_bound,
):
    result = real_shape_bound
    measured = np.linalg.norm(
        result.dominant_density_coefficients
        - result.trial_density_coefficients
    )

    assert measured <= result.tangent_odf_bound + result.coefficient_budget
    assert measured <= result.global_odf_bound + result.coefficient_budget
    assert result.tangent_odf_bound <= result.global_odf_bound
    assert result.measured_trial_density_difference == pytest.approx(
        measured,
        rel=2e-15,
    )


def test_tangent_map_bound_covers_an_independent_rotated_amplitude(
    real_propagator,
    real_shape_bound,
):
    result = real_shape_bound
    analysis = even_legendre_wlc_basis(
        result.analysis_maximum_degree,
        result.analysis_quadrature_points,
    )
    n = result.source_state_count
    tensors = analysis.gaunt_tensors[:, :n, :n]
    q = result.trial.trial_coefficients
    direction = np.linspace(-1.0, 1.0, n)
    direction -= q * np.dot(q, direction)
    direction /= np.linalg.norm(direction)
    sine = 0.07
    rotated = np.sqrt(1.0 - sine**2) * q + sine * direction
    trial_density = np.einsum("i,kij,j->k", q, tensors, q)
    rotated_density = np.einsum("i,kij,j->k", rotated, tensors, rotated)
    global_matrix = tensors.reshape(len(tensors), n * n)
    tangent_matrix = np.einsum("i,kij->kj", q, tensors)
    projector = np.eye(n) - np.outer(q, q)
    global_norm = np.linalg.svd(global_matrix, compute_uv=False)[0]
    tangent_norm = np.linalg.svd(tangent_matrix @ projector, compute_uv=False)[0]
    tangent_bound = (
        2.0 * tangent_norm * sine
        + (np.linalg.norm(trial_density) + global_norm) * sine**2
    )
    global_bound = np.sqrt(2.0) * global_norm * sine

    measured = np.linalg.norm(rotated_density - trial_density)
    assert measured <= tangent_bound + 2.0e-12
    assert measured <= global_bound + 2.0e-12


def test_heat_kernel_coefficients_and_tail_use_relative_norm_not_squared_norm(
    real_shape_bound,
):
    result = real_shape_bound
    degrees = result.analysis_degrees.astype(float)
    expected = np.sqrt(2.0 * degrees + 1.0) * np.exp(
        -degrees * (degrees + 1.0)
        / (4.0 * result.trial.localization_parameter)
    )
    squared_upper = float(
        result.heat_tail_fraction
        .certified_upper_relative_omitted_squared_l2_fraction
    )

    assert np.allclose(
        result.heat_kernel_coefficients,
        expected,
        rtol=2e-15,
        atol=0.0,
    )
    assert result.heat_tail_relative_norm_upper >= np.sqrt(squared_upper)
    assert result.heat_tail_relative_norm_upper**2 >= squared_upper
    assert result.heat_tail_relative_norm_upper <= np.nextafter(
        float(result.heat_tail_relative_norm_upper_decimal),
        np.inf,
    )
    assert result.heat_tail_fraction.converged


@pytest.mark.parametrize(
    "value",
    [
        Decimal(2),
        Decimal("8.426271948407123456789012345678901234567890123456789E-147"),
        Decimal("1.000000000000000000000000000000000000000000000000001E-300"),
    ],
)
def test_decimal_heat_tail_square_root_is_a_strict_upper_projection(value):
    root = dominant_shape_module._decimal_sqrt_upper(value)
    exact_product = Context(prec=140, rounding=ROUND_FLOOR).multiply(root, root)

    assert exact_product >= value


def test_full_relative_shape_bound_covers_direct_validation(real_shape_bound):
    result = real_shape_bound

    assert result.trial_heat_relative_mismatch > 0.0
    assert result.direct_represented_relative_error > 0.0
    assert result.direct_validation_upper <= (
        result.relative_shape_bound + result.bound_validation_allowance
    )
    assert result.relative_shape_bound < 1.0
    assert result.bound_validation_defect <= result.bound_validation_allowance
    assert result.status == "closed"


def test_dominant_shape_rejects_source_dimension_mismatch(real_propagator):
    malformed = replace(
        real_propagator,
        eigenvectors=real_propagator.eigenvectors[:-1],
    )

    with pytest.raises(ValueError, match="source.*dimensions"):
        evaluate_chapter5_wlc_dominant_shape_bound(
            malformed,
            predicted_localization_parameter=20.0,
        )


def test_dominant_shape_rejects_nonfinite_analysis_tensors(
    real_propagator,
    monkeypatch,
):
    original = dominant_shape_module.even_legendre_wlc_basis

    def nonfinite_basis(maximum_degree, quadrature_points):
        basis = original(maximum_degree, quadrature_points)
        tensors = np.array(basis.gaunt_tensors, copy=True)
        tensors[-1, 0, 0] = np.nan
        return replace(basis, gaunt_tensors=tensors)

    monkeypatch.setattr(
        dominant_shape_module,
        "even_legendre_wlc_basis",
        nonfinite_basis,
    )
    with pytest.raises(ValueError, match="Gaunt tensors.*finite"):
        evaluate_chapter5_wlc_dominant_shape_bound(
            real_propagator,
            predicted_localization_parameter=20.0,
        )


def test_dominant_shape_rejects_nonfinite_svd_output(
    real_propagator,
    monkeypatch,
):
    monkeypatch.setattr(
        dominant_shape_module.np.linalg,
        "svd",
        lambda *args, **kwargs: np.array([np.nan]),
    )

    with pytest.raises(ValueError, match="map norms.*finite"):
        evaluate_chapter5_wlc_dominant_shape_bound(
            real_propagator,
            predicted_localization_parameter=20.0,
        )


def test_dominant_shape_rejects_unconverged_heat_tail(
    real_propagator,
    real_shape_bound,
    monkeypatch,
):
    monkeypatch.setattr(
        dominant_shape_module,
        "evaluate_chapter5_wlc_modal_squared_l2_fraction",
        lambda *args, **kwargs: replace(
            real_shape_bound.heat_tail_fraction,
            converged=False,
        ),
    )

    with pytest.raises(ValueError, match="tail certificate did not converge"):
        evaluate_chapter5_wlc_dominant_shape_bound(
            real_propagator,
            predicted_localization_parameter=20.0,
        )


def _shape_checker_refinement(
    *,
    schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    roots=True,
    tails=True,
    crossings=True,
    modal=True,
    source_status="wlc_infinite_rigid_refinement_converged",
):
    points = []
    final_propagators = []
    for persistence_length, degrees in schedule:
        for maximum_degree in degrees:
            propagator = object()
            if maximum_degree == degrees[-1]:
                final_propagators.append(propagator)
            phase = SimpleNamespace(
                state=SimpleNamespace(propagator=propagator),
            )
            points.append(
                SimpleNamespace(
                    persistence_length=persistence_length,
                    maximum_degree=maximum_degree,
                    root=SimpleNamespace(
                        result=SimpleNamespace(
                            nematic=SimpleNamespace(result=phase),
                        ),
                    ),
                )
            )
    return (
        SimpleNamespace(
            schedule=schedule,
            points=tuple(points),
            finite_roots_converged=roots,
            tails_normalizable=tails,
            physical_crossings=crossings,
            modal_cutoff_converged=modal,
            status=source_status,
        ),
        final_propagators,
    )


def _shape_checker_diagnostic(
    index,
    *,
    status="closed",
    bound=0.12,
    direct_validation=0.04,
):
    alpha = 10.0 + index
    source_degree = CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE[index][1][-1]
    return SimpleNamespace(
        source_maximum_degree=source_degree,
        analysis_maximum_degree=2 * source_degree,
        trial=SimpleNamespace(
            localization_parameter=alpha,
            localization_ratio=0.9,
            angle=SimpleNamespace(
                rayleigh_quotient=1.2,
                residual_norm=0.03,
                top_two_even_spacing=0.4,
                residual_sine_bound=0.08,
                rayleigh_defect_sine_bound=0.05,
                selected_sine_bound=0.05,
            ),
        ),
        tangent_map_norm=1.1,
        global_map_norm=2.0,
        trial_heat_relative_mismatch=0.02,
        heat_tail_relative_norm_upper=1.0e-7,
        relative_shape_bound=bound,
        direct_validation_upper=direct_validation,
        bound_validation_allowance=1.0e-12,
        status=status,
    )


def test_dominant_shape_checker_smoke_truthfully_skips_full_continuation(capsys):
    status = shape_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_continuation=SKIPPED/NOT RUN" in output
    assert "status=not_run" in output
    assert "endpoint evidence" not in output


def test_dominant_shape_checker_uses_authoritative_schedule_and_endpoints(capsys):
    refinement, propagators = _shape_checker_refinement()
    seen_schedule = []
    seen_shapes = []

    def refinement_evaluator(schedule):
        seen_schedule.append(schedule)
        return refinement

    def shape_evaluator(propagator, predicted_localization_parameter):
        seen_shapes.append((propagator, predicted_localization_parameter))
        return _shape_checker_diagnostic(len(seen_shapes) - 1)

    status = shape_checker.main(
        ["--mode", "full"],
        refinement_evaluator=refinement_evaluator,
        shape_evaluator=shape_evaluator,
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
    )
    capsys.readouterr()

    assert status == 0
    assert seen_schedule == [CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    assert seen_schedule[0] is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    assert [item[0] for item in seen_shapes] == propagators
    assert [item[1] for item in seen_shapes] == pytest.approx(
        [2.0 * lp**0.8 for lp, _ in CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    )


def test_dominant_shape_checker_rejects_returned_truncated_schedule(capsys):
    refinement, _ = _shape_checker_refinement(
        schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE[:-1]
    )

    status = shape_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        shape_evaluator=lambda *args, **kwargs: _shape_checker_diagnostic(0),
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
    )
    output = capsys.readouterr().out

    assert status == 1
    assert "check=failed: status=not_converged" in output


def test_dominant_shape_checker_prints_nine_rows_and_labeled_powers(capsys):
    refinement, _ = _shape_checker_refinement()
    counter = iter(range(9))

    status = shape_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        shape_evaluator=lambda *args, **kwargs: _shape_checker_diagnostic(next(counter)),
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert lines[0] == "mode=full"
    assert sum(line[:1].isdigit() for line in lines) == 9
    assert any(
        line.startswith("effective_powers=evidence_label:numerical_endpoint_evidence ")
        for line in lines
    )
    assert lines[-1] == "check=passed: full endpoint evidence closed"


@pytest.mark.parametrize(
    (
        "refinement_kwargs",
        "local_status",
        "bound",
        "direct_validation",
        "expected",
    ),
    [
        ({"roots": False}, "closed", 0.12, 0.04, "not_converged"),
        (
            {"source_status": "wlc_infinite_rigid_root_not_converged"},
            "closed",
            0.12,
            0.04,
            "not_converged",
        ),
        ({}, "unresolved", 0.12, 0.04, "local_not_closed"),
        ({}, "closed", 0.21, 0.04, "shape_bound_too_large"),
        ({}, "closed", 0.12, 0.13, "validation_failed"),
    ],
)
def test_dominant_shape_checker_fails_closed(
    capsys,
    refinement_kwargs,
    local_status,
    bound,
    direct_validation,
    expected,
):
    refinement, _ = _shape_checker_refinement(**refinement_kwargs)
    counter = iter(range(9))

    status = shape_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        shape_evaluator=lambda *args, **kwargs: _shape_checker_diagnostic(
            next(counter),
            status=local_status,
            bound=bound,
            direct_validation=direct_validation,
        ),
        asymptote_evaluator=lambda: SimpleNamespace(localization_amplitude=2.0),
    )
    output = capsys.readouterr().out

    assert status == 1
    assert f"check=failed: status={expected}" in output

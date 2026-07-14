from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_dominant_shape import (
    evaluate_chapter5_wlc_harmonic_trial,
    evaluate_chapter5_wlc_spectral_angle_bound,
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
    coefficients = basis.basis_values @ (basis.grid.weights * values)
    coefficients /= np.linalg.norm(coefficients)
    if coefficients[0] < 0.0:
        coefficients = -coefficients
    return coefficients


def _rayleigh(generator, coefficients):
    return float(coefficients @ (generator @ coefficients))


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

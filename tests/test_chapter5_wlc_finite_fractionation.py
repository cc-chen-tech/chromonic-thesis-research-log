import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_finite_fractionation import (
    evaluate_chapter5_wlc_fractionation_tangent,
)
from chromonic.chapter5_wlc_reduced_free_energy import (
    solve_chapter5_wlc_constrained_amplitude,
)


def _constrained_state(amplitude):
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 4, dtype=float)
    state = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        amplitude=amplitude,
        initial_stable_field_coefficients=np.array(
            [-0.12, -0.025, -0.006, -0.0015, -0.0003]
        ),
        initial_lambda_effective=2.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=60,
    )
    assert state.converged
    return basis, lengths, state


def test_implicit_fractionation_tangent_closes_exact_identities():
    _, _, state = _constrained_state(-1.3)
    tangent = evaluate_chapter5_wlc_fractionation_tangent(
        constrained=state,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        finite_difference_step=2e-5,
    )

    assert tangent.differentiated_residual_norm < 1e-8
    assert abs(tangent.mass_derivative_residual) < 1e-8
    assert tangent.lambda_effective_derivative == pytest.approx(
        tangent.mass_identity_lambda_derivative,
        rel=2e-7,
        abs=2e-9,
    )
    assert tangent.mean_log_length_derivative == pytest.approx(
        tangent.covariance_mean_log_length_derivative,
        rel=2e-7,
        abs=2e-9,
    )
    assert tangent.response_per_monomer_monotone
    assert tangent.last_depleted_length < tangent.first_enriched_length
    assert tangent.mean_log_length_derivative < 0.0


def test_implicit_tangent_matches_resolved_centered_difference():
    basis, lengths, state = _constrained_state(-1.3)
    tangent = evaluate_chapter5_wlc_fractionation_tangent(
        constrained=state,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        finite_difference_step=1e-5,
    )
    step = 2e-4
    solved = []
    for amplitude in (-1.3 - step, -1.3 + step):
        solved.append(
            solve_chapter5_wlc_constrained_amplitude(
                basis=basis,
                lengths=lengths,
                molecular_density=4.3,
                amplitude=amplitude,
                initial_stable_field_coefficients=(
                    state.phase.state.field_coefficients[1:]
                ),
                initial_lambda_effective=state.phase.lambda_effective,
                beta=1.0,
                stacking_energy=0.0,
                excluded_volume_scale=1.0,
                persistence_length=10.0,
                tolerance=1e-11,
                max_iterations=60,
            )
        )
    minus, plus = solved
    numerical_log_populations = (
        np.log(plus.phase.state.aggregate_densities)
        - np.log(minus.phase.state.aggregate_densities)
    ) / (2.0 * step)
    numerical_lambda = (
        plus.phase.lambda_effective - minus.phase.lambda_effective
    ) / (2.0 * step)
    numerical_mean = (
        np.log(plus.phase.state.mean_length)
        - np.log(minus.phase.state.mean_length)
    ) / (2.0 * step)

    assert minus.converged and plus.converged
    assert np.allclose(
        tangent.log_population_derivatives,
        numerical_log_populations,
        rtol=2e-5,
        atol=2e-7,
    )
    assert tangent.lambda_effective_derivative == pytest.approx(
        numerical_lambda,
        rel=2e-5,
    )
    assert tangent.mean_log_length_derivative == pytest.approx(
        numerical_mean,
        rel=2e-5,
    )

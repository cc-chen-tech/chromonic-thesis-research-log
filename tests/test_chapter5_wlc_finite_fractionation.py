import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_finite_fractionation import (
    evaluate_chapter5_wlc_coexistence_fractionation,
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


def _normalizable_coexistence():
    basis = even_legendre_wlc_basis(12, 96)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 21, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        azimuth_points=96,
    )
    assert root.converged
    return root


def test_coexistence_fractionation_exactly_reconstructs_density_ratios():
    law = evaluate_chapter5_wlc_coexistence_fractionation(
        _normalizable_coexistence()
    )
    reconstructed = (
        law.orientation_log_partition_advantage
        + law.constant_field_density_penalty
        + law.physical_multiplier_mismatch
    )

    assert np.allclose(
        reconstructed,
        law.log_density_ratios,
        rtol=0.0,
        atol=1e-10,
    )
    assert law.max_abs_reconstruction_error < 1e-10
    assert law.physical_multiplier_residual < 2e-11


def test_normalizable_coexistence_has_long_chain_enrichment_spectrum():
    law = evaluate_chapter5_wlc_coexistence_fractionation(
        _normalizable_coexistence()
    )
    tail_slopes = np.diff(law.log_density_ratios[-6:])

    assert law.tails_normalizable
    assert law.isotropic_tail_exponent < 0.0
    assert law.nematic_tail_exponent < 0.0
    assert law.relative_tail_exponent > 0.0
    assert law.last_depleted_length == 3.0
    assert law.first_enriched_length == 4.0
    assert law.mean_length_ratio > 1.0
    assert np.allclose(
        tail_slopes,
        law.relative_tail_exponent,
        rtol=0.0,
        atol=2e-4,
    )


def test_unified_meanfield_strengthens_finite_amplitude_length_fractionation():
    basis = even_legendre_wlc_basis(12, 128)
    laws = []
    for strength in (0.1, 0.4):
        root = solve_chapter5_wlc_coexistence(
            basis=basis,
            lengths=np.arange(1, 21, dtype=float),
            initial_isotropic_molecular_density=2.5,
            initial_nematic_molecular_density=3.2,
            initial_field_coefficients=np.array(
                [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
            ),
            initial_lambda_effective=2.0,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            persistence_length=10.0,
            phase_tolerance=1e-9,
            coexistence_tolerance=2e-5,
            phase_max_iterations=80,
            coexistence_max_iterations=60,
            azimuth_points=128,
            maier_saupe_strength=strength,
        )
        law = evaluate_chapter5_wlc_coexistence_fractionation(root)
        reconstructed = (
            law.orientation_log_partition_advantage
            + law.constant_field_density_penalty
            + law.physical_multiplier_mismatch
        )

        assert root.converged and law.tails_normalizable
        assert np.allclose(
            reconstructed,
            law.log_density_ratios,
            rtol=0.0,
            atol=1e-10,
        )
        assert law.max_abs_reconstruction_error < 1e-10
        assert law.mean_length_ratio > 1.0
        laws.append(law)

    weak, strong = laws
    assert strong.mean_length_ratio > weak.mean_length_ratio
    assert strong.relative_tail_exponent > weak.relative_tail_exponent
    assert strong.first_enriched_length < weak.first_enriched_length


def test_unified_fractionation_tangent_closes_differentiated_residual():
    basis = even_legendre_wlc_basis(12, 96)
    constrained = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=np.arange(1, 5, dtype=float),
        molecular_density=3.0,
        amplitude=-1.0,
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )
    tangent = evaluate_chapter5_wlc_fractionation_tangent(
        constrained=constrained,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        finite_difference_step=1e-5,
        maier_saupe_strength=0.4,
    )

    assert constrained.converged
    assert tangent.differentiated_residual_norm < 1e-8
    assert abs(tangent.mass_derivative_residual) < 1e-8
    assert tangent.lambda_effective_derivative == pytest.approx(
        tangent.mass_identity_lambda_derivative,
        rel=2e-7,
        abs=2e-9,
    )

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_infinite_isotropic_state,
    solve_chapter5_wlc_infinite_coexistence,
    solve_chapter5_wlc_infinite_phase,
)
from chromonic.chapter5_wlc_infinite_reduced import (
    evaluate_chapter5_wlc_common_tangent,
    solve_chapter5_wlc_infinite_constrained_amplitude,
)


def test_infinite_zero_amplitude_reproduces_exact_isotropic_state():
    basis = even_legendre_wlc_basis(8, 64)
    reference = evaluate_chapter5_wlc_infinite_isotropic_state(
        basis=basis,
        molecular_density=0.8,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
    )
    constrained = solve_chapter5_wlc_infinite_constrained_amplitude(
        basis=basis,
        molecular_density=0.8,
        amplitude=0.0,
        initial_stable_field_coefficients=np.zeros(3),
        initial_lambda_effective=reference.lambda_effective + 0.1,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        persistence_length=10.0,
        tolerance=1e-11,
    )

    assert constrained.converged
    assert constrained.stable_residual_norm < 1e-11
    assert abs(constrained.p2_residual) < 1e-12
    assert constrained.phase.lambda_effective == pytest.approx(
        reference.lambda_effective,
        abs=2e-11,
    )
    assert constrained.phase.state.mean_length == pytest.approx(
        reference.mean_length,
        rel=2e-11,
    )
    assert constrained.reduced_free_energy.free_energy_density == pytest.approx(
        reference.free_energy_density,
        abs=2e-11,
    )


def test_infinite_constrained_reduction_recovers_full_nematic_root():
    basis = even_legendre_wlc_basis(12, 96)
    full = solve_chapter5_wlc_infinite_phase(
        basis=basis,
        molecular_density=2.75,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )
    constrained = solve_chapter5_wlc_infinite_constrained_amplitude(
        basis=basis,
        molecular_density=2.75,
        amplitude=full.result.state.field_coefficients[0],
        initial_stable_field_coefficients=(
            full.result.state.field_coefficients[1:] + 0.005
        ),
        initial_lambda_effective=full.result.lambda_effective + 0.02,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )

    assert full.converged and constrained.converged
    assert abs(constrained.p2_residual) < 2e-10
    assert constrained.phase.state.field_coefficients == pytest.approx(
        full.result.state.field_coefficients,
        abs=2e-9,
    )
    assert constrained.phase.lambda_effective == pytest.approx(
        full.result.lambda_effective,
        abs=2e-9,
    )
    assert constrained.reduced_free_energy.legendre_correction == pytest.approx(
        0.0,
        abs=2e-9,
    )
    assert constrained.reduced_free_energy.free_energy_density == pytest.approx(
        full.result.state.free_energy_density,
        abs=2e-9,
    )
    assert constrained.stable_jacobian_min_singular_value > 1e-4
    assert constrained.stable_jacobian_condition_number < 1e6
    assert abs(constrained.constrained_p2_mode_response) > 1e-4

    step = 1e-4
    profile_values = []
    for shifted_amplitude in (
        constrained.amplitude - step,
        constrained.amplitude + step,
    ):
        shifted = solve_chapter5_wlc_infinite_constrained_amplitude(
            basis=basis,
            molecular_density=2.75,
            amplitude=shifted_amplitude,
            initial_stable_field_coefficients=(
                constrained.phase.state.field_coefficients[1:]
            ),
            initial_lambda_effective=constrained.phase.lambda_effective,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            persistence_length=10.0,
            tolerance=1e-11,
            max_iterations=80,
            maier_saupe_strength=0.4,
        )
        assert shifted.converged
        profile_values.append(shifted.reduced_free_energy.free_energy_density)
    profile_derivative = (profile_values[1] - profile_values[0]) / (2.0 * step)

    assert abs(profile_derivative) < 2e-5


def test_infinite_constrained_free_energy_identity_holds_off_shell():
    basis = even_legendre_wlc_basis(12, 96)
    full = solve_chapter5_wlc_infinite_phase(
        basis=basis,
        molecular_density=2.75,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )
    amplitude = float(full.result.state.field_coefficients[0] + 0.08)
    constrained = solve_chapter5_wlc_infinite_constrained_amplitude(
        basis=basis,
        molecular_density=2.75,
        amplitude=amplitude,
        initial_stable_field_coefficients=full.result.state.field_coefficients[1:],
        initial_lambda_effective=full.result.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )

    assert full.converged and constrained.converged
    assert abs(constrained.p2_residual) > 1e-3
    step = 2e-5
    profile_values = []
    for shifted_amplitude in (amplitude - step, amplitude + step):
        shifted = solve_chapter5_wlc_infinite_constrained_amplitude(
            basis=basis,
            molecular_density=2.75,
            amplitude=shifted_amplitude,
            initial_stable_field_coefficients=(
                constrained.phase.state.field_coefficients[1:]
            ),
            initial_lambda_effective=constrained.phase.lambda_effective,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            persistence_length=10.0,
            tolerance=1e-11,
            max_iterations=80,
            maier_saupe_strength=0.4,
        )
        assert shifted.converged
        profile_values.append(shifted.reduced_free_energy.free_energy_density)
    profile_derivative = (profile_values[1] - profile_values[0]) / (2.0 * step)
    identity_rhs = (
        -2.75
        * constrained.constrained_p2_mode_response
        * constrained.p2_residual
    )

    assert abs(profile_derivative) > 1e-3
    assert profile_derivative == pytest.approx(identity_rhs, rel=3e-4, abs=2e-6)


def _infinite_coexistence_root(basis):
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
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
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=96,
        maier_saupe_strength=0.4,
    )
    finite_nematic = finite.result.nematic.result
    infinite = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=finite_nematic.state.field_coefficients,
        initial_lambda_effective=finite_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=80,
        coexistence_max_iterations=100,
        maier_saupe_strength=0.4,
    )
    assert finite.converged and infinite.converged
    return infinite


def test_infinite_common_tangent_is_equivalent_to_full_coexistence_residual():
    basis = even_legendre_wlc_basis(12, 96)
    root = _infinite_coexistence_root(basis)
    coexistence = root.result
    nematic = coexistence.nematic.result
    common_tangent = evaluate_chapter5_wlc_common_tangent(
        basis=basis,
        isotropic_molecular_density=coexistence.isotropic_molecular_density,
        nematic_molecular_density=coexistence.nematic_molecular_density,
        nematic_amplitude=nematic.state.field_coefficients[0],
        initial_stable_field_coefficients=nematic.state.field_coefficients[1:],
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        stable_tolerance=1e-11,
        stable_max_iterations=80,
        maier_saupe_strength=0.4,
    )

    assert common_tangent.nematic.converged
    assert common_tangent.tails_normalizable
    assert common_tangent.amplitude_stationarity_residual == pytest.approx(
        nematic.field_residuals[0],
        abs=3e-10,
    )
    assert common_tangent.multiplier_residual == pytest.approx(
        coexistence.multiplier_residual,
        abs=3e-10,
    )
    assert common_tangent.pressure_residual == pytest.approx(
        coexistence.pressure_residual,
        abs=3e-10,
    )
    assert common_tangent.max_abs_residual < 3e-9
    assert abs(common_tangent.tangent_residual) < 3e-9

import numpy as np
import pytest

from chromonic.chapter5_annealed import (
    evaluate_chapter5_annealed_isotropic_state,
)
from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    evaluate_chapter5_wlc_free_energy,
    solve_chapter5_wlc_coexistence,
    solve_chapter5_wlc_phase,
)
from chromonic.chapter5_wlc_reduced_free_energy import (
    find_chapter5_wlc_profile_stationary_points,
    scan_chapter5_wlc_reduced_profile,
    solve_chapter5_wlc_constrained_amplitude,
)


def test_constrained_solver_requires_p2_basis():
    basis = even_legendre_wlc_basis(0, 32)

    with pytest.raises(ValueError, match="P2"):
        solve_chapter5_wlc_constrained_amplitude(
            basis=basis,
            lengths=np.arange(1, 4, dtype=float),
            molecular_density=1.0,
            amplitude=0.0,
            initial_stable_field_coefficients=np.array([]),
            initial_lambda_effective=1.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )


def test_zero_amplitude_reproduces_annealed_isotropic_state():
    basis = even_legendre_wlc_basis(8, 64)
    lengths = np.arange(1, 9, dtype=float)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=0.8,
        length_cutoff=len(lengths),
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        azimuth_points=128,
    )
    result = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=0.8,
        amplitude=0.0,
        initial_stable_field_coefficients=np.zeros(3),
        initial_lambda_effective=-np.log(reference.geometric_ratio) + 0.1,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        persistence_length=10.0,
        tolerance=1e-10,
    )

    assert result.converged
    assert result.stable_residual_norm < 1e-10
    assert abs(result.p2_residual) < 1e-12
    assert result.phase.state.mean_length == pytest.approx(
        reference.functional.molecular_density
        / reference.functional.aggregate_density,
        rel=2e-10,
    )
    assert result.free_energy.free_energy_density == pytest.approx(
        reference.functional.free_energy_density,
        rel=3e-4,
    )


def test_constrained_solver_recovers_independent_nematic_root():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 4, dtype=float)
    full = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        initial_field_coefficients=np.array(
            [-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    expected_free_energy = evaluate_chapter5_wlc_free_energy(
        full.result.state,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    constrained = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        amplitude=full.result.state.field_coefficients[0],
        initial_stable_field_coefficients=(
            full.result.state.field_coefficients[1:] + 0.01
        ),
        initial_lambda_effective=full.result.lambda_effective + 0.05,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
    )

    assert full.converged and constrained.converged
    assert abs(constrained.p2_residual) < 1e-9
    assert np.allclose(
        constrained.phase.state.field_coefficients,
        full.result.state.field_coefficients,
        rtol=1e-8,
        atol=1e-10,
    )
    assert constrained.phase.lambda_effective == pytest.approx(
        full.result.lambda_effective,
        rel=1e-9,
    )
    assert constrained.phase.state.mean_length == pytest.approx(
        full.result.state.mean_length,
        rel=1e-9,
    )
    assert constrained.phase.state.total_order_parameter == pytest.approx(
        full.result.state.total_order_parameter,
        rel=1e-9,
    )
    assert constrained.free_energy.free_energy_density == pytest.approx(
        expected_free_energy.free_energy_density,
        rel=1e-9,
    )
    assert constrained.reduced_free_energy.legendre_correction == pytest.approx(
        0.0,
        abs=2e-9,
    )
    assert constrained.reduced_free_energy.free_energy_density == pytest.approx(
        expected_free_energy.free_energy_density,
        rel=1e-9,
    )


def test_off_shell_profile_restores_nonzero_legendre_correction():
    basis = even_legendre_wlc_basis(12, 96)
    constrained = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=np.arange(1, 4, dtype=float),
        molecular_density=4.3,
        amplitude=-1.3,
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=2.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
    )

    assert constrained.converged
    assert abs(constrained.p2_residual) > 1e-2
    assert abs(constrained.reduced_free_energy.legendre_correction) > 1e-2
    assert constrained.reduced_free_energy.free_energy_density != pytest.approx(
        constrained.free_energy.free_energy_density,
        abs=1e-2,
    )


def test_profile_continuation_recovers_isotropic_and_nematic_stationary_points():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 4, dtype=float)
    amplitudes = np.linspace(0.0, -2.0, 21)
    profile = scan_chapter5_wlc_reduced_profile(
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        amplitudes=amplitudes,
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=2.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    roots = find_chapter5_wlc_profile_stationary_points(
        profile=profile,
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        stable_tolerance=1e-10,
        p2_tolerance=1e-9,
        max_iterations=60,
    )

    assert profile.converged
    assert np.allclose(
        [point.amplitude for point in profile.points],
        amplitudes,
    )
    assert len(roots) == 2
    assert roots[0].amplitude == pytest.approx(0.0, abs=1e-12)
    assert roots[1].amplitude == pytest.approx(-1.54236342, abs=2e-7)
    assert roots[1].phase.state.total_order_parameter > 0.8
    assert roots[1].phase.max_abs_residual < 1e-8


def test_reduced_free_energy_is_stationary_at_nematic_residual_root():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 4, dtype=float)
    amplitude = -1.54236342
    step = 1e-4
    values = []
    for candidate_amplitude in (amplitude - step, amplitude + step):
        candidate = solve_chapter5_wlc_constrained_amplitude(
            basis=basis,
            lengths=lengths,
            molecular_density=4.3,
            amplitude=candidate_amplitude,
            initial_stable_field_coefficients=np.array(
                [-0.1685, -0.0342, -0.00794, -0.00189, -0.00044]
            ),
            initial_lambda_effective=2.2843,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
            tolerance=1e-11,
            max_iterations=60,
        )
        assert candidate.converged
        values.append(candidate.reduced_free_energy.free_energy_density)
    derivative = (values[1] - values[0]) / (2.0 * step)

    assert abs(derivative) < 2e-5


def test_reduced_stationary_states_reproduce_coexistence_endpoints():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 4, dtype=float)
    coexistence = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=lengths,
        initial_isotropic_molecular_density=3.1,
        initial_nematic_molecular_density=4.3,
        initial_field_coefficients=np.array(
            [-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-9,
        coexistence_tolerance=1e-7,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        azimuth_points=96,
    )
    result = coexistence.result
    isotropic = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=result.isotropic_molecular_density,
        amplitude=0.0,
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=-np.log(result.isotropic.geometric_ratio),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
    )
    full_nematic = result.nematic.result
    nematic = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=result.nematic_molecular_density,
        amplitude=full_nematic.state.field_coefficients[0],
        initial_stable_field_coefficients=(
            full_nematic.state.field_coefficients[1:]
        ),
        initial_lambda_effective=full_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
    )

    assert coexistence.converged and isotropic.converged and nematic.converged
    assert abs(isotropic.p2_residual) < 1e-10
    assert abs(nematic.p2_residual) < 1e-9
    assert isotropic.reduced_free_energy.legendre_correction == pytest.approx(
        0.0,
        abs=1e-10,
    )
    assert nematic.reduced_free_energy.legendre_correction == pytest.approx(
        0.0,
        abs=2e-9,
    )
    assert nematic.reduced_free_energy.free_energy_density == pytest.approx(
        evaluate_chapter5_wlc_free_energy(
            full_nematic.state, 1.0, 0.0, 1.0
        ).free_energy_density,
        rel=1e-10,
    )
    assert abs(result.multiplier_residual) < 1e-7
    assert abs(result.pressure_residual) < 1e-7


def test_unified_reduced_profile_is_stationary_at_independent_full_root():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 5, dtype=float)
    strength = 0.4
    full = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=lengths,
        molecular_density=3.0,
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
        maier_saupe_strength=strength,
    )
    state = full.result.state
    constrained = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=3.0,
        amplitude=state.field_coefficients[0],
        initial_stable_field_coefficients=state.field_coefficients[1:],
        initial_lambda_effective=full.result.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=strength,
    )
    step = 1e-4
    values = []
    for amplitude in (
        state.field_coefficients[0] - step,
        state.field_coefficients[0] + step,
    ):
        shifted = solve_chapter5_wlc_constrained_amplitude(
            basis=basis,
            lengths=lengths,
            molecular_density=3.0,
            amplitude=amplitude,
            initial_stable_field_coefficients=state.field_coefficients[1:],
            initial_lambda_effective=full.result.lambda_effective,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            persistence_length=10.0,
            tolerance=1e-11,
            max_iterations=80,
            maier_saupe_strength=strength,
        )
        assert shifted.converged
        values.append(shifted.reduced_free_energy.free_energy_density)
    derivative = (values[1] - values[0]) / (2.0 * step)

    assert full.converged and constrained.converged
    assert abs(constrained.p2_residual) < 1e-9
    assert constrained.reduced_free_energy.maier_saupe_free_energy_density < 0.0
    assert constrained.reduced_free_energy.legendre_correction == pytest.approx(
        0.0,
        abs=2e-9,
    )
    assert abs(derivative) < 2e-5


def test_unified_reduced_profile_restores_nonzero_off_shell_correction():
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
        tolerance=1e-10,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )

    assert constrained.converged
    assert abs(constrained.p2_residual) > 1e-3
    assert abs(constrained.reduced_free_energy.legendre_correction) > 1e-3
    assert constrained.reduced_free_energy.maier_saupe_free_energy_density < 0.0


def test_unified_profile_carries_strength_into_stationary_root_recovery():
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 5, dtype=float)
    profile = scan_chapter5_wlc_reduced_profile(
        basis=basis,
        lengths=lengths,
        molecular_density=3.0,
        amplitudes=np.linspace(-1.4, -0.8, 13),
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )
    roots = find_chapter5_wlc_profile_stationary_points(
        profile=profile,
        basis=basis,
        lengths=lengths,
        molecular_density=3.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        stable_tolerance=1e-10,
        p2_tolerance=1e-8,
        max_iterations=80,
    )

    assert profile.maier_saupe_strength == 0.4
    assert roots
    assert min(abs(root.p2_residual) for root in roots) < 1e-8

    with pytest.raises(ValueError, match="does not match"):
        find_chapter5_wlc_profile_stationary_points(
            profile=profile,
            basis=basis,
            lengths=lengths,
            molecular_density=3.0,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            persistence_length=10.0,
            maier_saupe_strength=0.0,
        )


@pytest.mark.parametrize("strength", [-0.1, np.nan])
def test_stationary_recovery_rejects_invalid_meanfield_on_empty_profile(strength):
    basis = even_legendre_wlc_basis(8, 64)
    profile = scan_chapter5_wlc_reduced_profile(
        basis=basis,
        lengths=np.arange(1, 4, dtype=float),
        molecular_density=1.0,
        amplitudes=np.array([0.0]),
        initial_stable_field_coefficients=np.zeros(3),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )

    with pytest.raises(ValueError, match="maier_saupe_strength"):
        find_chapter5_wlc_profile_stationary_points(
            profile=profile,
            basis=basis,
            lengths=np.arange(1, 4, dtype=float),
            molecular_density=1.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
            maier_saupe_strength=strength,
        )

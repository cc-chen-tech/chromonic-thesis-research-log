import numpy as np
import pytest

from chromonic.chapter5_annealed import (
    evaluate_chapter5_annealed_isotropic_state,
)
from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    evaluate_chapter5_wlc_free_energy,
    solve_chapter5_wlc_phase,
)
from chromonic.chapter5_wlc_reduced_free_energy import (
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

import numpy as np
import pytest


def test_annealed_isotropic_state_obeys_finite_mass_action_sum():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
    )
    from chromonic.odf import axisymmetric_grid

    state = evaluate_chapter5_annealed_isotropic_state(
        grid=axisymmetric_grid(32),
        molecular_density=0.8,
        length_cutoff=12,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )

    assert np.isclose(
        np.dot(state.functional.lengths, state.functional.aggregate_densities),
        0.8,
        rtol=0.0,
        atol=1e-11,
    )
    expected = np.exp(-1.4) * state.geometric_ratio ** state.functional.lengths
    assert np.allclose(state.functional.aggregate_densities, expected, rtol=1e-12)
    assert np.max(np.abs(state.reaction_residuals)) < 3e-4
    assert state.tail_exponent == np.log(state.geometric_ratio)


def test_annealed_isotropic_large_cutoff_matches_infinite_geometric_sums():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
    )
    from chromonic.odf import axisymmetric_grid

    state = evaluate_chapter5_annealed_isotropic_state(
        grid=axisymmetric_grid(32),
        molecular_density=0.35,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    ratio = state.geometric_ratio
    expected_molecular = np.exp(-1.4) * ratio / (1.0 - ratio) ** 2
    expected_aggregate = np.exp(-1.4) * ratio / (1.0 - ratio)
    expected_pressure = expected_aggregate + 0.2 * (np.pi / 4.0) * 0.35**2

    assert ratio < 0.8
    assert np.isclose(expected_molecular, 0.35, rtol=1e-10)
    assert np.isclose(
        state.functional.aggregate_density,
        expected_aggregate,
        rtol=1e-10,
    )
    assert np.isclose(
        state.functional.osmotic_pressure,
        expected_pressure,
        rtol=3e-4,
    )
    assert state.tail_normalizability_status == "annealed_tail_normalizable"


def test_annealed_phase_residual_closes_on_isotropic_reference():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
        evaluate_chapter5_annealed_phase_residual,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(32)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=0.8,
        length_cutoff=8,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    residual = evaluate_chapter5_annealed_phase_residual(
        grid=grid,
        lengths=reference.functional.lengths,
        molecular_density=0.8,
        field=np.full(grid.nodes.size, np.pi / 4.0),
        beta_lambda_1=reference.beta_lambda_1,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )

    assert residual.residual_vector.shape == (grid.nodes.size + 1,)
    assert abs(residual.molecular_density_residual) < 1e-11
    assert residual.max_field_residual < 3e-4
    assert np.max(np.abs(residual.reaction_residuals)) < 3e-4
    assert np.allclose(
        residual.functional.distributions,
        1.0,
        rtol=0.0,
        atol=1e-13,
    )


def test_annealed_phase_residual_preserves_length_dependent_odf_normalization():
    from chromonic.chapter5_annealed import evaluate_chapter5_annealed_phase_residual
    from chromonic.odf import axisymmetric_grid, integrate, legendre_p2

    grid = axisymmetric_grid(24)
    residual = evaluate_chapter5_annealed_phase_residual(
        grid=grid,
        lengths=np.arange(1, 7, dtype=float),
        molecular_density=3.0,
        field=np.pi / 4.0 - 0.15 * legendre_p2(grid.nodes),
        beta_lambda_1=0.8,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=1.0,
        azimuth_points=64,
    )

    assert all(
        np.isclose(integrate(grid, row), 1.0, atol=1e-13)
        for row in residual.functional.distributions
    )
    assert np.all(np.diff(residual.functional.order_parameters) > 0.0)
    assert np.isfinite(residual.residual_vector).all()


def test_annealed_phase_residual_rejects_excluded_density_overflow():
    from chromonic.chapter5_annealed import evaluate_chapter5_annealed_phase_residual
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(16)
    with pytest.raises(ValueError, match="excluded-volume density would overflow"):
        evaluate_chapter5_annealed_phase_residual(
            grid=grid,
            lengths=np.array([1.0, 2.0]),
            molecular_density=1.0,
            field=np.full(grid.nodes.size, -100.0),
            beta_lambda_1=0.0,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            azimuth_points=32,
        )


def test_annealed_phase_solver_recovers_isotropic_branch():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
        solve_chapter5_annealed_phase_state,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(20)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=0.8,
        length_cutoff=6,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=48,
    )
    root = solve_chapter5_annealed_phase_state(
        grid=grid,
        lengths=reference.functional.lengths,
        molecular_density=0.8,
        initial_field=np.full(grid.nodes.size, np.pi / 4.0),
        initial_beta_lambda_1=reference.beta_lambda_1,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        tolerance=5e-7,
        max_iterations=12,
        finite_difference_step=2e-5,
        azimuth_points=48,
    )

    assert root.converged
    assert root.result.max_abs_residual < 5e-7
    assert np.isclose(
        root.result.beta_lambda_1,
        reference.beta_lambda_1,
        atol=5e-5,
    )
    assert np.max(np.abs(root.result.functional.order_parameters)) < 1e-5


def test_annealed_phase_solver_finds_ordered_monodisperse_state():
    from chromonic.chapter5_annealed import solve_chapter5_annealed_phase_state
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(24)
    root = solve_chapter5_annealed_phase_state(
        grid=grid,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field=np.pi / 4.0 - 0.5 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        tolerance=2e-6,
        max_iterations=30,
        finite_difference_step=5e-5,
        azimuth_points=64,
    )

    assert root.converged
    assert root.result.max_abs_residual < 2e-6
    assert np.max(np.abs(root.result.reaction_residuals)) < 3e-5
    assert root.result.functional.order_parameters[0] > 0.5
    assert root.status == "ordered_phase_converged"


def test_annealed_coexistence_recovers_monodisperse_onsager_pair():
    from chromonic.chapter5_annealed import (
        chapter5_annealed_nematic_fraction,
        solve_chapter5_annealed_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(24)
    root = solve_chapter5_annealed_coexistence_root(
        grid=grid,
        lengths=np.array([1.0]),
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        initial_nematic_field=np.pi / 4.0 - 0.5 * legendre_p2(grid.nodes),
        initial_nematic_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        phase_tolerance=3e-6,
        coexistence_tolerance=8e-5,
        phase_max_iterations=30,
        coexistence_max_iterations=16,
        finite_difference_step=3e-4,
        azimuth_points=64,
    )

    assert root.converged
    assert root.result.max_abs_residual < 8e-5
    assert root.result.nematic.result.functional.order_parameters[0] > 0.5
    assert np.isclose(
        root.result.isotropic_molecular_density,
        4.18916,
        rtol=3e-3,
    )
    assert np.isclose(
        root.result.nematic_molecular_density,
        5.33674,
        rtol=3e-3,
    )
    midpoint = 0.5 * (
        root.result.isotropic_molecular_density
        + root.result.nematic_molecular_density
    )
    assert np.isclose(chapter5_annealed_nematic_fraction(root, midpoint), 0.5)
    assert root.status in {
        "annealed_coexistence_converged",
        "annealed_tail_non_normalizable",
    }


def test_annealed_tail_status_rejects_nonnegative_exponent():
    from chromonic.chapter5_annealed import classify_chapter5_annealed_tail

    assert classify_chapter5_annealed_tail(-0.2) == "annealed_tail_normalizable"
    assert classify_chapter5_annealed_tail(0.0) == "annealed_tail_non_normalizable"
    assert classify_chapter5_annealed_tail(0.2) == "annealed_tail_non_normalizable"


def test_annealed_cutoff_refinement_records_thermodynamic_and_tail_errors():
    from chromonic.chapter5_annealed import (
        diagnose_chapter5_annealed_cutoff_refinement,
    )

    refinement = diagnose_chapter5_annealed_cutoff_refinement(
        length_cutoffs=(1, 2),
        grid_points=16,
        azimuth_points=32,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        phase_tolerance=2e-5,
        coexistence_tolerance=5e-4,
    )

    assert len(refinement.points) == 2
    assert refinement.length_cutoffs == (1, 2)
    assert np.isfinite(refinement.isotropic_tail_exponents).all()
    assert np.isfinite(refinement.nematic_tail_exponents).all()
    assert np.isfinite(refinement.maximum_thermodynamic_residuals).all()
    assert refinement.status in {
        "annealed_cutoff_refinement_converged",
        "annealed_tail_non_normalizable",
        "length_cutoff_not_converged",
    }


def test_annealed_cutoff_continuation_keeps_ordered_l3_branch():
    from chromonic.chapter5_annealed import (
        diagnose_chapter5_annealed_cutoff_refinement,
    )

    refinement = diagnose_chapter5_annealed_cutoff_refinement(
        length_cutoffs=(1, 2, 3),
        grid_points=20,
        azimuth_points=48,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        phase_tolerance=2e-5,
        coexistence_tolerance=5e-4,
    )

    point = refinement.points[-1]
    result = point.root.result
    assert point.root.converged
    assert result.max_abs_residual < 5e-4
    assert result.nematic.result.functional.order_parameters.max() > 0.8
    assert result.nematic_molecular_density / result.isotropic_molecular_density > 1.4
    assert point.root.status == "annealed_tail_non_normalizable"

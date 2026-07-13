from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_spherical_entropy import (
    chapter6_aligned_cell_virial_bridge,
    chapter6_full_sphere_quadrature,
    chapter6_spherical_onsager_actions,
    chapter6_spherical_orientation_tensors,
    chapter6_spherical_p2_pair_averages,
    chapter6_watson_odfs,
    evaluate_chapter6_spherical_free_energy,
    evaluate_chapter6_spherical_odf_derivative,
    solve_chapter6_spherical_odfs,
)
from chromonic.chapter6_spherocylinder import (
    evaluate_chapter6_spherocylinder_free_energy,
)


def test_aligned_cell_bridge_has_predicted_cubic_remainder():
    ratios = []
    for placement_cells in (2.0e5, 4.0e5):
        bridge = chapter6_aligned_cell_virial_bridge(
            cylinder_count=20.0,
            placement_cells=placement_cells,
            excluded_cells=7.0,
        )
        ratios.append(bridge.cubic_remainder_ratio)

    assert ratios[0] == pytest.approx(1.0, rel=5e-4)
    assert abs(ratios[1] - 1.0) < abs(ratios[0] - 1.0)


def test_aligned_cell_bridge_is_stable_in_the_extreme_dilute_limit():
    for occupied_fraction in (1e-6, 1e-8, 1e-10):
        bridge = chapter6_aligned_cell_virial_bridge(
            cylinder_count=1.0,
            placement_cells=1.0 / occupied_fraction,
            excluded_cells=1.0,
        )

        assert bridge.cubic_remainder_ratio == pytest.approx(
            1.0,
            rel=6e-7,
        )


def test_aligned_cell_bridge_preserves_representable_ultradilute_remainder():
    bridge = chapter6_aligned_cell_virial_bridge(
        cylinder_count=1.0,
        placement_cells=1e108,
        excluded_cells=1.0,
    )

    assert bridge.predicted_cubic_remainder > 0.0
    assert bridge.cubic_remainder > 0.0
    assert bridge.cubic_remainder_ratio == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("cylinder_count", "placement_cells", "excluded_cells", "message"),
    [
        (0.0, 50.0, 5.0, "cylinder_count"),
        (10.0, 0.0, 5.0, "placement_cells"),
        (10.0, 50.0, 0.0, "excluded_cells"),
        (10.0, 50.0, 5.0, "remaining placement"),
    ],
)
def test_aligned_cell_bridge_rejects_invalid_or_overlap_states(
    cylinder_count,
    placement_cells,
    excluded_cells,
    message,
):
    with pytest.raises(ValueError, match=message):
        chapter6_aligned_cell_virial_bridge(
            cylinder_count=cylinder_count,
            placement_cells=placement_cells,
            excluded_cells=excluded_cells,
        )


def test_full_sphere_quadrature_has_exact_antipodal_map():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=18,
        azimuth_points=36,
    )

    assert np.sum(sphere.weights) == pytest.approx(1.0, abs=2e-15)
    assert np.max(
        np.abs(np.linalg.norm(sphere.directions, axis=1) - 1.0)
    ) < 2e-15
    assert np.array_equal(
        sphere.antipodal_indices[sphere.antipodal_indices],
        np.arange(len(sphere.weights)),
    )
    assert np.max(
        np.abs(
            sphere.directions[sphere.antipodal_indices]
            + sphere.directions
        )
    ) < 3e-15
    assert np.max(
        np.abs(
            sphere.weights[sphere.antipodal_indices] - sphere.weights
        )
    ) < 2e-15


def test_isotropic_full_sphere_onsager_average_is_pi_over_four():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=32,
        azimuth_points=96,
    )
    isotropic = np.ones((1, len(sphere.weights)))
    action = chapter6_spherical_onsager_actions(
        sphere,
        isotropic,
        block_size=96,
    )[0]

    assert np.dot(sphere.weights, action) == pytest.approx(
        np.pi / 4.0,
        abs=3e-5,
    )
    assert np.max(action) - np.min(action) < 2e-5


def test_nonaxisymmetric_y22_has_full_sphere_kernel_eigenvalues():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=32,
        azimuth_points=96,
    )
    x, y, _ = sphere.directions.T
    y22 = 0.5 * np.sqrt(15.0) * (x**2 - y**2)
    action = chapter6_spherical_onsager_actions(
        sphere,
        y22[None, :],
        block_size=96,
    )[0]
    projection = np.dot(sphere.weights, y22 * action)
    tensors = chapter6_spherical_orientation_tensors(
        sphere,
        y22[None, :],
    )

    assert np.dot(sphere.weights, y22) == pytest.approx(0.0, abs=2e-15)
    assert np.dot(sphere.weights, y22**2) == pytest.approx(
        1.0,
        abs=2e-13,
    )
    assert projection == pytest.approx(-np.pi / 32.0, abs=2e-5)
    assert chapter6_spherical_p2_pair_averages(tensors)[0, 0] == (
        pytest.approx(1.0 / 5.0, abs=2e-13)
    )


@pytest.mark.parametrize(
    ("polar_points", "azimuth_points", "message"),
    [
        (1, 36, "polar_points"),
        (18, 1, "azimuth_points"),
        (18, 35, "even"),
        (18.5, 36, "integer"),
    ],
)
def test_full_sphere_quadrature_rejects_invalid_orders(
    polar_points,
    azimuth_points,
    message,
):
    with pytest.raises((TypeError, ValueError), match=message):
        chapter6_full_sphere_quadrature(
            polar_points=polar_points,
            azimuth_points=azimuth_points,
        )


@pytest.mark.parametrize(
    "replacement",
    [
        {"weights": "rescale"},
        {"polar_weights": "nan"},
    ],
)
def test_full_sphere_operators_reject_malformed_quadrature(replacement):
    sphere = chapter6_full_sphere_quadrature(
        polar_points=8,
        azimuth_points=16,
    )
    if replacement == {"weights": "rescale"}:
        malformed = replace(sphere, weights=2.0 * sphere.weights)
    else:
        polar_weights = sphere.polar_weights.copy()
        polar_weights[0] = np.nan
        malformed = replace(sphere, polar_weights=polar_weights)

    with pytest.raises(ValueError, match="quadrature"):
        chapter6_spherical_onsager_actions(
            malformed,
            np.ones((1, len(malformed.weights))),
        )


def _axis_angle_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.cos(angle) * np.eye(3)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * cross
    )


def _tensor_odf(sphere, tensor):
    field = np.einsum(
        "ni,ij,nj->n",
        sphere.directions,
        tensor,
        sphere.directions,
    )
    field -= np.max(field)
    return np.exp(field)


def _spherical_free_state(sphere, distributions):
    rows = np.asarray(distributions, dtype=float)
    if rows.ndim == 1:
        rows = rows[None, :]
    species = len(rows)
    return evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=np.arange(1, species + 1, dtype=float),
        aggregate_densities=np.linspace(0.08, 0.03, species),
        distributions=rows,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.05,
        maier_saupe_strength=0.2,
        kernel_block_size=96,
    )


def test_generic_biaxial_free_energy_is_rotation_invariant():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=28,
        azimuth_points=84,
    )
    tensor = np.array(
        [[0.8, -0.3, 0.2], [-0.3, -0.1, 0.4], [0.2, 0.4, -0.7]]
    )
    rotation = _axis_angle_rotation(
        np.array([1.0, 2.0, -1.0]),
        0.73,
    )
    first = _tensor_odf(sphere, tensor)
    second = _tensor_odf(sphere, rotation @ tensor @ rotation.T)
    state_a = _spherical_free_state(sphere, first)
    state_b = _spherical_free_state(sphere, second)

    assert state_a.orientational_free_energy_density == pytest.approx(
        state_b.orientational_free_energy_density,
        abs=3e-8,
    )
    assert state_a.rod_rod_free_energy_density == pytest.approx(
        state_b.rod_rod_free_energy_density,
        abs=3e-8,
    )
    assert state_a.maier_saupe_free_energy_density == pytest.approx(
        state_b.maier_saupe_free_energy_density,
        abs=3e-8,
    )
    assert state_a.free_energy_density == pytest.approx(
        state_b.free_energy_density,
        abs=5e-8,
    )


def test_axisymmetric_state_matches_tracked_legendre_ledger_term_by_term():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=24,
        azimuth_points=72,
    )
    basis = even_legendre_wlc_basis(
        maximum_degree=8,
        quadrature_points=24,
    )
    def odfs_at(nodes):
        p2 = 0.5 * (3.0 * nodes**2 - 1.0)
        p4 = (35.0 * nodes**4 - 30.0 * nodes**2 + 3.0) / 8.0
        return np.vstack(
            [
                1.0 + 0.25 * p2,
                1.0 + 0.35 * p2 + 0.08 * p4,
            ]
        )

    polar = odfs_at(basis.grid.nodes)
    full = np.repeat(
        odfs_at(sphere.polar_nodes),
        len(sphere.azimuths),
        axis=1,
    )
    lengths = np.array([1.0, 2.0])
    densities = np.array([0.08, 0.03])
    spherical = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=full,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.05,
        maier_saupe_strength=0.2,
        kernel_block_size=96,
    )
    axisymmetric = evaluate_chapter6_spherocylinder_free_energy(
        basis=basis,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=polar,
        solvent_density=0.7,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.05,
        solvent_diameter=0.2,
        maier_saupe_strength=0.2,
    )

    assert spherical.stacking_free_energy_density == pytest.approx(
        axisymmetric.stacking_free_energy_density,
        abs=2e-15,
    )
    assert spherical.aggregate_mixing_free_energy_density == pytest.approx(
        axisymmetric.aggregate_mixing_free_energy_density,
        abs=2e-15,
    )
    assert spherical.orientational_free_energy_density == pytest.approx(
        axisymmetric.orientational_free_energy_density,
        abs=2e-13,
    )
    assert spherical.rod_rod_free_energy_density == pytest.approx(
        axisymmetric.rod_rod_free_energy_density,
        abs=2e-7,
    )
    assert spherical.maier_saupe_free_energy_density == pytest.approx(
        axisymmetric.maier_saupe_free_energy_density,
        abs=2e-13,
    )


def test_watson_alignment_trades_excluded_volume_for_orientation_entropy():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=32,
        azimuth_points=96,
    )
    concentrations = np.array([0.0, 4.0, 16.0])
    distributions = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=concentrations,
        directors=np.array([0.3, -0.4, np.sqrt(0.75)]),
    )
    state = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=np.ones(3),
        aggregate_densities=np.ones(3),
        distributions=distributions,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.05,
        maier_saupe_strength=0.0,
        kernel_block_size=96,
    )
    diagonal_excluded = np.diag(state.pair_angular_averages)

    assert diagonal_excluded[0] == pytest.approx(np.pi / 4.0, abs=2e-5)
    assert np.all(np.diff(diagonal_excluded) < 0.0)
    assert np.all(np.diff(state.orientational_entropies_per_particle) > 0.0)
    assert state.orientational_entropies_per_particle[0] == pytest.approx(
        0.0,
        abs=2e-15,
    )


def test_raw_pair_angular_average_converges_with_sphere_cutoff():
    values = []
    for polar_points, azimuth_points in (
        (44, 132),
        (52, 156),
        (60, 180),
    ):
        sphere = chapter6_full_sphere_quadrature(
            polar_points=polar_points,
            azimuth_points=azimuth_points,
        )
        distribution = chapter6_watson_odfs(
            quadrature=sphere,
            concentrations=np.array([16.0]),
            directors=np.array([0.3, -0.4, np.sqrt(0.75)]),
        )
        state = evaluate_chapter6_spherical_free_energy(
            quadrature=sphere,
            lengths=np.array([1.0]),
            aggregate_densities=np.array([1.0]),
            distributions=distribution,
            beta=1.0,
            stacking_energy=0.0,
            rod_diameter=0.05,
            kernel_block_size=96,
        )
        values.append(state.pair_angular_averages[0, 0])

    assert abs(values[1] - values[2]) < abs(values[0] - values[1])
    assert abs(values[1] - values[2]) < 2e-5


def test_full_sphere_free_energy_rejects_nonapolar_odf():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=12,
        azimuth_points=24,
    )
    polar = 1.0 + 0.1 * sphere.directions[:, 2]

    with pytest.raises(ValueError, match="apolar"):
        _spherical_free_state(sphere, polar)


def _generic_two_species_state():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=14,
        azimuth_points=28,
    )
    first_tensor = np.array(
        [[0.4, 0.1, -0.2], [0.1, -0.3, 0.15], [-0.2, 0.15, -0.1]]
    )
    second_tensor = np.array(
        [[-0.2, 0.25, 0.1], [0.25, 0.35, -0.05], [0.1, -0.05, -0.15]]
    )
    distributions = np.vstack(
        [
            _tensor_odf(sphere, first_tensor),
            _tensor_odf(sphere, second_tensor),
        ]
    )
    state = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=np.array([1.0, 2.5]),
        aggregate_densities=np.array([0.07, 0.025]),
        distributions=distributions,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.08,
        maier_saupe_strength=0.4,
        kernel_block_size=64,
    )
    return state


def _apolar_zero_mass_direction(state, species):
    x, y, z = state.quadrature.directions.T
    if species == 0:
        direction = x**2 - y**2 + 0.3 * (3.0 * z**2 - 1.0)
    else:
        direction = x * y + 0.2 * (x * z) ** 2
    direction = 0.5 * (
        direction + direction[state.quadrature.antipodal_indices]
    )
    direction -= np.dot(state.quadrature.weights, direction)
    direction /= np.max(np.abs(direction))
    return direction


def test_analytic_euler_fields_match_directional_finite_differences():
    state = _generic_two_species_state()
    derivative = evaluate_chapter6_spherical_odf_derivative(state)
    epsilon = 1.0e-6

    for species in range(2):
        direction = _apolar_zero_mass_direction(state, species)
        plus = state.distributions.copy()
        minus = state.distributions.copy()
        plus[species] += epsilon * direction
        minus[species] -= epsilon * direction
        arguments = dict(
            quadrature=state.quadrature,
            lengths=state.lengths,
            aggregate_densities=state.aggregate_densities,
            beta=state.beta,
            stacking_energy=state.stacking_energy,
            rod_diameter=state.rod_diameter,
            maier_saupe_strength=state.maier_saupe_strength,
            kernel_block_size=64,
        )
        numerical = (
            evaluate_chapter6_spherical_free_energy(
                distributions=plus,
                **arguments,
            ).free_energy_density
            - evaluate_chapter6_spherical_free_energy(
                distributions=minus,
                **arguments,
            ).free_energy_density
        ) / (2.0 * epsilon)
        analytic = state.aggregate_densities[species] * np.dot(
            state.quadrature.weights,
            direction * derivative.euler_fields[species],
        )

        assert numerical == pytest.approx(analytic, rel=3e-6, abs=2e-9)


def test_zero_density_species_is_masked_from_stationarity():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=10,
        azimuth_points=20,
    )
    distributions = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=np.array([0.0, 8.0]),
        directors=np.array(
            [[0.0, 0.0, 1.0], [0.3, 0.4, np.sqrt(0.75)]]
        ),
    )
    state = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=np.array([1.0, 2.0]),
        aggregate_densities=np.array([0.1, 0.0]),
        distributions=distributions,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.05,
    )
    derivative = evaluate_chapter6_spherical_odf_derivative(state)

    assert np.all(derivative.stationarity_residuals[1] == 0.0)
    assert derivative.max_stationarity_residual == pytest.approx(
        np.max(np.abs(derivative.stationarity_residuals[0]))
    )


def test_zero_density_species_may_have_zero_linear_odf_support():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=10,
        azimuth_points=20,
    )
    distributions = np.ones((2, len(sphere.weights)))
    distributions[1, 0] = 0.0
    distributions[1, sphere.antipodal_indices[0]] = 0.0
    state = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=np.array([1.0, 2.0]),
        aggregate_densities=np.array([0.1, 0.0]),
        distributions=distributions,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.05,
    )

    derivative = evaluate_chapter6_spherical_odf_derivative(state)

    assert np.all(derivative.stationarity_residuals[1] == 0.0)


def test_backtracked_full_sphere_iteration_closes_low_density_stationarity():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=12,
        azimuth_points=24,
    )
    initial = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=np.array([2.0, 4.0]),
        directors=np.array(
            [
                [1.0, 1.0, 0.5],
                [-0.3, 0.8, 1.0],
            ]
        ),
    )
    root = solve_chapter6_spherical_odfs(
        quadrature=sphere,
        lengths=np.array([1.0, 2.0]),
        aggregate_densities=np.array([0.005, 0.003]),
        initial_distributions=initial,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.05,
        maier_saupe_strength=0.0,
        tolerance=1e-9,
        max_iterations=200,
        initial_mix=0.5,
        minimum_mix=1e-8,
        kernel_block_size=64,
    )

    assert root.stationary
    assert root.status == "stationary"
    assert root.iterations > 0
    assert np.all(np.diff(root.free_energy_history) <= 2e-14)
    assert root.stationarity_history[-1] < 1e-9
    assert root.stationarity_history[-1] < root.stationarity_history[0]
    assert np.max(np.abs(root.state.distributions - 1.0)) < 2e-3
    assert np.all(np.asarray(root.accepted_mix_history) > 0.0)


def test_finite_density_generic_director_solver_preserves_apolarity():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=16,
        azimuth_points=32,
    )
    initial = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=np.array([8.0]),
        directors=np.array([0.3, -0.4, np.sqrt(0.75)]),
    )
    root = solve_chapter6_spherical_odfs(
        quadrature=sphere,
        lengths=np.array([3.0]),
        aggregate_densities=np.array([0.1]),
        initial_distributions=initial,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=1.0,
        tolerance=1e-8,
        max_iterations=300,
        initial_mix=0.3,
        minimum_mix=1e-9,
        kernel_block_size=64,
    )

    assert root.stationary
    assert np.max(root.state.apolarity_errors) < 2e-14
    assert np.max(
        np.abs(
            root.state.distributions
            - root.state.distributions[:, sphere.antipodal_indices]
        )
    ) < 2e-14


def test_strong_meanfield_solver_keeps_finite_log_odf_support():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=12,
        azimuth_points=24,
    )
    initial = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=np.array([16.0]),
        directors=np.array([0.3, -0.4, np.sqrt(0.75)]),
    )
    root = solve_chapter6_spherical_odfs(
        quadrature=sphere,
        lengths=np.array([1.0]),
        aggregate_densities=np.array([1.0]),
        initial_distributions=initial,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.05,
        maier_saupe_strength=1000.0,
        tolerance=1e-8,
        max_iterations=500,
        initial_mix=0.2,
        minimum_mix=1e-10,
        kernel_block_size=64,
    )

    assert root.stationary
    assert np.all(np.isfinite(root.state.log_distributions))
    assert root.derivative.max_stationarity_residual < 1e-8
    assert np.max(root.state.log_distributions) > 0.0
    assert np.min(root.state.log_distributions) < -745.0


def test_stationary_root_is_not_claimed_to_be_a_free_energy_minimum():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=16,
        azimuth_points=32,
    )
    arguments = dict(
        quadrature=sphere,
        lengths=np.array([1.0]),
        aggregate_densities=np.array([1.0]),
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=1e-12,
        maier_saupe_strength=10.0,
    )
    root = solve_chapter6_spherical_odfs(
        initial_distributions=np.ones((1, len(sphere.weights))),
        **arguments,
    )
    competitor = evaluate_chapter6_spherical_free_energy(
        distributions=chapter6_watson_odfs(
            sphere,
            concentrations=np.array([20.0]),
            directors=np.array([0.0, 0.0, 1.0]),
        ),
        **arguments,
    )

    assert root.stationary
    assert root.status == "stationary"
    assert competitor.free_energy_density < root.state.free_energy_density


def test_spherical_odf_solver_rejects_zero_support():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=8,
        azimuth_points=16,
    )
    initial = np.ones((1, len(sphere.weights)))
    initial[0, 0] = 0.0
    initial[0, sphere.antipodal_indices[0]] = 0.0

    with pytest.raises(ValueError, match="strictly positive"):
        solve_chapter6_spherical_odfs(
            quadrature=sphere,
            lengths=np.array([1.0]),
            aggregate_densities=np.array([0.01]),
            initial_distributions=initial,
            beta=1.0,
            stacking_energy=0.0,
            rod_diameter=0.05,
        )


def test_spherical_odf_solver_rejects_zero_density_species():
    sphere = chapter6_full_sphere_quadrature(
        polar_points=8,
        azimuth_points=16,
    )
    initial = np.ones((2, len(sphere.weights)))

    with pytest.raises(ValueError, match="strictly positive"):
        solve_chapter6_spherical_odfs(
            quadrature=sphere,
            lengths=np.array([1.0, 2.0]),
            aggregate_densities=np.array([0.01, 0.0]),
            initial_distributions=initial,
            beta=1.0,
            stacking_energy=0.0,
            rod_diameter=0.05,
        )


def test_full_sphere_entropy_reproduction_closes_every_gate():
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{root / 'src'}:{root}"
    completed = subprocess.run(
        [sys.executable, "scripts/check_chapter6_spherical_entropy.py"],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "cell_virial_bridge=1" in completed.stdout
    assert "nonaxisymmetric_y22=1" in completed.stdout
    assert "axisymmetric_reduction=1" in completed.stdout
    assert "odf_stationarity=1" in completed.stdout
    assert "angular_cutoff_convergence=1" in completed.stdout
    assert "finite_density_apolar_solver=1" in completed.stdout
    assert "strong_meanfield_log_solver=1" in completed.stdout
    assert (
        "check=passed: Chapter 6 full-sphere hard-particle entropy closed "
        "through second virial order"
        in completed.stdout
    )

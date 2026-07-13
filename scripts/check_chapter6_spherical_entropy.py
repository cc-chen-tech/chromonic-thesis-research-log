"""Reproduce the Chapter 6 full-sphere cylinder-entropy closure."""

from __future__ import annotations

import numpy as np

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


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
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


def _tensor_odf(directions: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    log_values = np.einsum(
        "ni,ij,nj->n",
        directions,
        tensor,
        directions,
    )
    return np.exp(log_values - np.max(log_values))


def _free_state(sphere, distributions):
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


def _kernel_metrics() -> dict[str, float]:
    sphere = chapter6_full_sphere_quadrature(32, 96)
    x, y, _ = sphere.directions.T
    isotropic = np.ones_like(x)
    y22 = 0.5 * np.sqrt(15.0) * (x**2 - y**2)
    actions = chapter6_spherical_onsager_actions(
        sphere,
        np.vstack([isotropic, y22]),
        block_size=96,
    )
    isotropic_average = float(np.dot(sphere.weights, actions[0]))
    y22_eigenvalue = float(np.dot(sphere.weights, y22 * actions[1]))
    tensors = chapter6_spherical_orientation_tensors(
        sphere,
        y22[None, :],
    )
    p2_eigenvalue = float(
        chapter6_spherical_p2_pair_averages(tensors)[0, 0]
    )
    return {
        "sphere_weight_error": float(abs(np.sum(sphere.weights) - 1.0)),
        "sphere_antipodal_error": float(
            np.max(
                np.abs(
                    sphere.directions[sphere.antipodal_indices]
                    + sphere.directions
                )
            )
        ),
        "isotropic_onsager_error": float(
            abs(isotropic_average - np.pi / 4.0)
        ),
        "isotropic_field_range": float(np.ptp(actions[0])),
        "y22_onsager_error": float(
            abs(y22_eigenvalue + np.pi / 32.0)
        ),
        "y22_p2_error": float(abs(p2_eigenvalue - 1.0 / 5.0)),
    }


def _rotation_error() -> float:
    sphere = chapter6_full_sphere_quadrature(28, 84)
    tensor = np.array(
        [[0.8, -0.3, 0.2], [-0.3, -0.1, 0.4], [0.2, 0.4, -0.7]]
    )
    rotation = _axis_angle_rotation(np.array([1.0, 2.0, -1.0]), 0.73)
    first = _free_state(sphere, _tensor_odf(sphere.directions, tensor))
    second = _free_state(
        sphere,
        _tensor_odf(
            sphere.directions,
            rotation @ tensor @ rotation.T,
        ),
    )
    return float(abs(first.free_energy_density - second.free_energy_density))


def _axisymmetric_term_error() -> float:
    sphere = chapter6_full_sphere_quadrature(24, 72)
    basis = even_legendre_wlc_basis(8, 24)

    def odfs_at(nodes):
        p2 = 0.5 * (3.0 * nodes**2 - 1.0)
        p4 = (35.0 * nodes**4 - 30.0 * nodes**2 + 3.0) / 8.0
        return np.vstack(
            [
                1.0 + 0.25 * p2,
                1.0 + 0.35 * p2 + 0.08 * p4,
            ]
        )

    lengths = np.array([1.0, 2.0])
    densities = np.array([0.08, 0.03])
    spherical = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=np.repeat(
            odfs_at(sphere.polar_nodes),
            len(sphere.azimuths),
            axis=1,
        ),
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
        distributions=odfs_at(basis.grid.nodes),
        solvent_density=0.7,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.05,
        solvent_diameter=0.2,
        maier_saupe_strength=0.2,
    )
    spherical_terms = np.array(
        [
            spherical.stacking_free_energy_density,
            spherical.aggregate_mixing_free_energy_density,
            spherical.orientational_free_energy_density,
            spherical.rod_rod_free_energy_density,
            spherical.maier_saupe_free_energy_density,
        ]
    )
    axisymmetric_terms = np.array(
        [
            axisymmetric.stacking_free_energy_density,
            axisymmetric.aggregate_mixing_free_energy_density,
            axisymmetric.orientational_free_energy_density,
            axisymmetric.rod_rod_free_energy_density,
            axisymmetric.maier_saupe_free_energy_density,
        ]
    )
    return float(np.max(np.abs(spherical_terms - axisymmetric_terms)))


def _derivative_error() -> float:
    sphere = chapter6_full_sphere_quadrature(14, 28)
    tensors = (
        np.array(
            [
                [
                    [0.4, 0.1, -0.2],
                    [0.1, -0.3, 0.15],
                    [-0.2, 0.15, -0.1],
                ],
                [
                    [-0.2, 0.25, 0.1],
                    [0.25, 0.35, -0.05],
                    [0.1, -0.05, -0.15],
                ],
            ]
        )
    )
    distributions = np.vstack(
        [_tensor_odf(sphere.directions, tensor) for tensor in tensors]
    )
    arguments = dict(
        quadrature=sphere,
        lengths=np.array([1.0, 2.5]),
        aggregate_densities=np.array([0.07, 0.025]),
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.08,
        maier_saupe_strength=0.4,
        kernel_block_size=64,
    )
    state = evaluate_chapter6_spherical_free_energy(
        distributions=distributions,
        **arguments,
    )
    derivative = evaluate_chapter6_spherical_odf_derivative(state)
    x, y, z = sphere.directions.T
    directions = [
        x**2 - y**2 + 0.3 * (3.0 * z**2 - 1.0),
        x * y + 0.2 * (x * z) ** 2,
    ]
    epsilon = 1e-6
    errors = []
    for species, direction in enumerate(directions):
        direction = 0.5 * (
            direction + direction[sphere.antipodal_indices]
        )
        direction -= np.dot(sphere.weights, direction)
        direction /= np.max(np.abs(direction))
        plus = state.distributions.copy()
        minus = state.distributions.copy()
        plus[species] += epsilon * direction
        minus[species] -= epsilon * direction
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
            sphere.weights,
            direction * derivative.euler_fields[species],
        )
        errors.append(
            abs(numerical - analytic)
            / max(1e-12, abs(numerical), abs(analytic))
        )
    return float(max(errors))


def _solver_root():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    initial = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=np.array([2.0, 4.0]),
        directors=np.array(
            [[1.0, 1.0, 0.5], [-0.3, 0.8, 1.0]]
        ),
    )
    return solve_chapter6_spherical_odfs(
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


def _alignment_metrics() -> tuple[np.ndarray, np.ndarray]:
    sphere = chapter6_full_sphere_quadrature(32, 96)
    distributions = chapter6_watson_odfs(
        quadrature=sphere,
        concentrations=np.array([0.0, 4.0, 16.0]),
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
    return (
        np.diag(state.pair_angular_averages),
        state.orientational_entropies_per_particle,
    )


def run_chapter6_spherical_entropy_check() -> dict[str, object]:
    """Evaluate every analytic and numerical gate used by the research log."""

    bridge = chapter6_aligned_cell_virial_bridge(20.0, 2e5, 7.0)
    metrics = _kernel_metrics()
    metrics["cell_cubic_remainder_ratio_error"] = float(
        abs(bridge.cubic_remainder_ratio - 1.0)
    )
    metrics["rotation_free_energy_error"] = _rotation_error()
    metrics["axisymmetric_max_term_error"] = _axisymmetric_term_error()
    metrics["directional_derivative_relative_error"] = _derivative_error()
    root = _solver_root()
    excluded, entropies = _alignment_metrics()
    metrics["solver_stationarity_residual"] = float(
        root.derivative.max_stationarity_residual
    )
    metrics["solver_max_energy_increase"] = float(
        max(0.0, np.max(np.diff(root.free_energy_history)))
    )
    metrics["aligned_angular_average"] = float(excluded[-1])
    metrics["nematic_angular_average"] = float(excluded[1])
    metrics["isotropic_angular_average"] = float(excluded[0])
    checks = {
        "cell_virial_bridge": (
            metrics["cell_cubic_remainder_ratio_error"] < 5e-4
        ),
        "sphere_geometry": (
            metrics["sphere_weight_error"] < 2e-15
            and metrics["sphere_antipodal_error"] < 3e-15
        ),
        "isotropic_kernel": (
            metrics["isotropic_onsager_error"] < 2e-5
            and metrics["isotropic_field_range"] < 2e-5
        ),
        "nonaxisymmetric_y22": (
            metrics["y22_onsager_error"] < 2e-5
            and metrics["y22_p2_error"] < 2e-13
        ),
        "rotation_covariance": metrics["rotation_free_energy_error"] < 5e-8,
        "axisymmetric_reduction": (
            metrics["axisymmetric_max_term_error"] < 2e-7
        ),
        "variational_derivative": (
            metrics["directional_derivative_relative_error"] < 3e-6
        ),
        "odf_stationarity": (
            root.converged
            and metrics["solver_stationarity_residual"] < 1e-8
            and metrics["solver_max_energy_increase"] < 2e-14
        ),
        "alignment_limit": (
            np.all(np.diff(excluded) < 0.0)
            and np.all(np.diff(entropies) > 0.0)
            and excluded[0] > excluded[1] > excluded[2]
        ),
    }
    return {
        "bridge": bridge,
        "metrics": metrics,
        "checks": checks,
        "solver_root": root,
        "alignment_excluded": excluded,
        "alignment_entropies": entropies,
    }


def main() -> None:
    result = run_chapter6_spherical_entropy_check()
    metrics = result["metrics"]
    checks = result["checks"]
    root = result["solver_root"]
    excluded = result["alignment_excluded"]
    entropies = result["alignment_entropies"]
    print("chapter6_full_sphere_cylinder_entropy")
    for name, value in metrics.items():
        print(f"{name}={value:.12g}")
    print(
        "alignment_angular_averages="
        + ",".join(f"{value:.12g}" for value in excluded)
    )
    print(
        "alignment_orientation_entropies="
        + ",".join(f"{value:.12g}" for value in entropies)
    )
    print(f"solver_iterations={root.iterations}")
    print(f"solver_status={root.status}")
    for name, passed in checks.items():
        print(f"{name}={int(passed)}")
    if not all(checks.values()):
        raise SystemExit("chapter6_full_sphere_entropy_check_failed")
    print(
        "check=passed: Chapter 6 full-sphere entropy closed at second virial order"
    )


if __name__ == "__main__":
    main()

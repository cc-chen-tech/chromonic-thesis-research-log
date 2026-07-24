"""Reproduce the exact-infinite full-sphere annealed rigid-aggregate closure."""

from __future__ import annotations

import numpy as np

from chromonic.chapter6_spherical_annealed import (
    classify_chapter6_spherical_annealed_competing_roots,
    evaluate_chapter6_spherical_annealed_isotropic_state,
    evaluate_chapter6_spherical_annealed_population,
    evaluate_chapter6_spherical_annealed_state,
    scan_chapter6_spherical_annealed_coexistence_bracket,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
    evaluate_chapter6_spherical_free_energy,
)


def _generic_apolar_log_ratios(sphere) -> np.ndarray:
    x, y, z = sphere.directions.T
    return -0.9 + 0.14 * (x**2 - y**2) + 0.08 * x * y - 0.03 * z**2


def _population_error() -> float:
    sphere = chapter6_full_sphere_quadrature(12, 24)
    logs = _generic_apolar_log_ratios(sphere)
    population = evaluate_chapter6_spherical_annealed_population(
        sphere,
        molecular_density=0.7,
        log_ratios=logs,
    )
    lengths = np.arange(1, 401, dtype=float)
    terms = np.exp(np.outer(lengths, logs))
    raw_molecular = np.einsum("l,ln->n", lengths, terms)
    amplitude = 0.7 / np.dot(sphere.weights, raw_molecular)
    explicit = np.vstack(
        [
            amplitude * np.sum(terms, axis=0),
            amplitude * raw_molecular,
            amplitude * np.einsum("l,ln->n", lengths**2, terms),
        ]
    )
    exact = np.vstack(
        [
            population.aggregate_orientation_density,
            population.molecular_orientation_density,
            population.second_moment_orientation_density,
        ]
    )
    return float(np.max(np.abs(exact - explicit)))


def _fixed_length_reconstruction_error() -> float:
    sphere = chapter6_full_sphere_quadrature(16, 32)
    logs = _generic_apolar_log_ratios(sphere)
    state = evaluate_chapter6_spherical_annealed_state(
        quadrature=sphere,
        molecular_density=0.7,
        log_ratios=logs,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.08,
        maier_saupe_strength=0.3,
        kernel_block_size=64,
    )
    lengths = np.arange(1, 121, dtype=float)
    populations = state.population.amplitude * np.exp(
        np.outer(lengths, logs)
    )
    densities = np.einsum(
        "ni,i->n",
        populations,
        sphere.weights,
        optimize=False,
    )
    finite = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=populations / densities[:, None],
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.08,
        maier_saupe_strength=0.3,
        kernel_block_size=64,
    )
    exact_terms = np.array(
        [
            state.stacking_free_energy_density,
            state.ideal_free_energy_density,
            state.hard_free_energy_density,
            state.maier_saupe_free_energy_density,
            state.free_energy_density,
        ]
    )
    finite_terms = np.array(
        [
            finite.stacking_free_energy_density,
            finite.aggregate_mixing_free_energy_density
            + finite.orientational_free_energy_density,
            finite.rod_rod_free_energy_density,
            finite.maier_saupe_free_energy_density,
            finite.free_energy_density,
        ]
    )
    return float(np.max(np.abs(exact_terms - finite_terms)))


def _strong_order_competition():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    competition = classify_chapter6_spherical_annealed_competing_roots(
        quadrature=sphere,
        molecular_density=0.5,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        seed_concentration=6.0,
        tolerance=1e-8,
        max_iterations=500,
        initial_mix=0.2,
        minimum_mix=1e-10,
        perturbation_size=2e-4,
        kernel_block_size=64,
    )
    tensor_norms = np.linalg.norm(competition.tensor_eigenvalues, axis=1)
    isotropic_index = int(np.argmin(tensor_norms))
    return competition, isotropic_index


def _rotation_errors() -> np.ndarray:
    tensor = np.array(
        [[0.8, -0.3, 0.2], [-0.3, -0.1, 0.4], [0.2, 0.4, -0.7]]
    )
    axis = np.array([1.0, 2.0, -1.0])
    axis /= np.linalg.norm(axis)
    angle = 0.73
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    rotation = (
        np.cos(angle) * np.eye(3)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * cross
    )
    rotated = rotation @ tensor @ rotation.T
    maximum = float(np.linalg.eigvalsh(tensor)[-1])
    errors = []
    for polar_points, azimuth_points in ((12, 36), (20, 60), (28, 84)):
        sphere = chapter6_full_sphere_quadrature(polar_points, azimuth_points)
        isotropic = evaluate_chapter6_spherical_annealed_isotropic_state(
            sphere,
            molecular_density=0.5,
            beta=1.0,
            stacking_energy=0.4,
            rod_diameter=0.08,
            maier_saupe_strength=0.3,
            kernel_block_size=96,
        )
        energies = []
        for candidate in (tensor, rotated):
            shape = np.einsum(
                "ni,ij,nj->n", sphere.directions, candidate, sphere.directions
            )
            state = evaluate_chapter6_spherical_annealed_state(
                quadrature=sphere,
                molecular_density=0.5,
                log_ratios=(
                    isotropic.population.log_ratios[0]
                    + 1.5 * (shape - maximum)
                ),
                beta=1.0,
                stacking_energy=0.4,
                rod_diameter=0.08,
                maier_saupe_strength=0.3,
                kernel_block_size=96,
            )
            energies.append(state.free_energy_density)
        errors.append(abs(energies[0] - energies[1]))
    return np.asarray(errors)


def _rigid_branch_scans():
    scans = []
    for polar_points, azimuth_points in ((10, 30), (12, 36), (14, 42)):
        sphere = chapter6_full_sphere_quadrature(polar_points, azimuth_points)
        reference = evaluate_chapter6_spherical_annealed_isotropic_state(
            sphere,
            molecular_density=0.85,
            beta=1.0,
            stacking_energy=0.0,
            rod_diameter=1.0,
            kernel_block_size=72,
        )
        z = sphere.directions[:, 2]
        seed = (
            reference.population.log_ratios[0]
            + 5.0 * (z**2 - np.max(z**2))
        )
        scans.append(
            scan_chapter6_spherical_annealed_coexistence_bracket(
                quadrature=sphere,
                nematic_molecular_densities=np.array([0.85, 0.75, 0.68, 0.65]),
                initial_nematic_log_ratios=seed,
                beta=1.0,
                stacking_energy=0.0,
                rod_diameter=1.0,
                maier_saupe_strength=0.0,
                phase_tolerance=2e-7,
                phase_max_iterations=1800,
                initial_mix=0.06,
                minimum_mix=1e-12,
                kernel_block_size=72,
            )
        )
    return tuple(scans)


def main() -> None:
    population_error = _population_error()
    reconstruction_error = _fixed_length_reconstruction_error()
    competition, isotropic_index = _strong_order_competition()
    preferred = competition.preferred_root
    preferred_order = float(
        np.linalg.eigvalsh(preferred.state.total_orientation_tensor)[-1]
    )
    stationary_ok = bool(
        preferred.stationary
        and preferred.state.max_stationarity_residual < 1e-8
        and abs(preferred.state.pressure_identity_error) < 1e-8
        and preferred.state.population.tail_gap > 0.0
    )
    unstable_isotropic_rejected = bool(
        competition.minimum_tested_curvatures[isotropic_index] < 0.0
        and preferred.state.free_energy_density
        < competition.roots[isotropic_index].state.free_energy_density
        and preferred_order > 0.2
        and competition.tested_local_minimum
    )
    rotation_errors = _rotation_errors()
    rotation_ok = bool(
        np.all(np.diff(rotation_errors) < 0.0)
        and rotation_errors[-1] < 2e-7
    )
    scans = _rigid_branch_scans()
    pressure_rows = [
        np.array(
            [point.residual.pressure_residual for point in scan.valid_points]
        )
        for scan in scans
    ]
    chemical_errors = [
        abs(point.residual.chemical_potential_residual)
        for scan in scans
        for point in scan.valid_points
    ]
    rigid_sign_ok = bool(
        all(len(scan.valid_points) == 4 for scan in scans)
        and all(not scan.pressure_bracket_found for scan in scans)
        and all(np.all(row > 0.0) for row in pressure_rows)
        and max(chemical_errors) < 5e-10
    )

    checks = {
        "exact_infinite_population": population_error < 3e-12,
        "fixed_length_reconstruction": reconstruction_error < 1e-11,
        "stationary_thermodynamics": stationary_ok,
        "unstable_isotropic_rejected": unstable_isotropic_rejected,
        "smooth_rotation_cutoff": rotation_ok,
        "rigid_stationary_sample_pressure_sign": rigid_sign_ok,
    }
    print(f"population_max_error={population_error:.12e}")
    print(f"fixed_reconstruction_max_error={reconstruction_error:.12e}")
    print(
        "stationary_residual="
        f"{preferred.state.max_stationarity_residual:.12e}"
    )
    print(
        "pressure_identity_error="
        f"{preferred.state.pressure_identity_error:.12e}"
    )
    print(f"preferred_order_parameter={preferred_order:.12e}")
    print(
        "isotropic_minimum_tested_curvature="
        f"{competition.minimum_tested_curvatures[isotropic_index]:.12e}"
    )
    print(
        "ordered_orientation_degeneracy_spread="
        f"{competition.orientation_degeneracy_spread:.12e}"
    )
    print(
        "angular_degeneracy_converged="
        f"{int(competition.angular_degeneracy_converged)}"
    )
    print(
        "smooth_rotation_errors="
        + ",".join(f"{error:.12e}" for error in rotation_errors)
    )
    for cutoff, row in zip(((10, 30), (12, 36), (14, 42)), pressure_rows):
        print(
            f"rigid_stationary_pressure_residuals_{cutoff[0]}x{cutoff[1]}="
            + ",".join(f"{value:.12e}" for value in row)
        )
    print(f"equal_mu_max_error={max(chemical_errors):.12e}")
    for name, passed in checks.items():
        print(f"{name}={int(passed)}")
    if not all(checks.values()):
        failed = ", ".join(name for name, passed in checks.items() if not passed)
        raise SystemExit(f"check=failed: {failed}")
    print(
        "check=passed: exact-infinite full-sphere rigid stationary samples "
        "show no pressure sign change on the tested window"
    )


if __name__ == "__main__":
    main()

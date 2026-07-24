from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from chromonic.chapter6_spherical_annealed import (
    classify_chapter6_spherical_annealed_competing_roots,
    evaluate_chapter6_spherical_annealed_coexistence_residual,
    evaluate_chapter6_spherical_annealed_isotropic_state,
    evaluate_chapter6_spherical_annealed_population,
    evaluate_chapter6_spherical_annealed_state,
    scan_chapter6_spherical_annealed_coexistence_bracket,
    solve_chapter6_spherical_annealed_phase,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
    evaluate_chapter6_spherical_free_energy,
)


def _generic_apolar_log_ratios(sphere):
    x, y, z = sphere.directions.T
    return -0.9 + 0.14 * (x**2 - y**2) + 0.08 * x * y - 0.03 * z**2


def test_annealed_population_matches_explicit_long_geometric_sums():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    log_ratios = _generic_apolar_log_ratios(sphere)
    molecular_density = 0.7
    population = evaluate_chapter6_spherical_annealed_population(
        quadrature=sphere,
        molecular_density=molecular_density,
        log_ratios=log_ratios,
    )

    lengths = np.arange(1, 401, dtype=float)
    terms = np.exp(np.outer(lengths, log_ratios))
    raw_aggregate = np.sum(terms, axis=0)
    raw_molecular = np.einsum("l,ln->n", lengths, terms)
    raw_second = np.einsum("l,ln->n", lengths**2, terms)
    amplitude = molecular_density / np.dot(
        sphere.weights,
        raw_molecular,
    )

    assert population.amplitude == pytest.approx(amplitude, rel=2e-13)
    assert population.molecular_density == pytest.approx(
        molecular_density,
        abs=2e-13,
    )
    assert np.max(
        np.abs(
            population.aggregate_orientation_density
            - amplitude * raw_aggregate
        )
    ) < 2e-13
    assert np.max(
        np.abs(
            population.molecular_orientation_density
            - amplitude * raw_molecular
        )
    ) < 2e-13
    assert np.max(
        np.abs(
            population.second_moment_orientation_density
            - amplitude * raw_second
        )
    ) < 2e-12
    assert population.tail_gap == pytest.approx(-np.max(log_ratios))


@pytest.mark.parametrize(
    ("density", "message"),
    [(0.0, "molecular_density"), (np.inf, "molecular_density")],
)
def test_annealed_population_rejects_invalid_density(density, message):
    sphere = chapter6_full_sphere_quadrature(8, 16)
    with pytest.raises(ValueError, match=message):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=density,
            log_ratios=-np.ones(len(sphere.weights)),
        )


def test_annealed_population_rejects_nonnegative_tail_node():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    log_ratios = -np.ones(len(sphere.weights))
    log_ratios[0] = 0.0
    log_ratios[sphere.antipodal_indices[0]] = 0.0

    with pytest.raises(ValueError, match="strictly negative"):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=0.4,
            log_ratios=log_ratios,
        )


def test_annealed_population_rejects_unrepresentable_geometric_moments():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    with pytest.raises(ValueError, match="geometric moments are not representable"):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=0.4,
            log_ratios=np.full(len(sphere.weights), -1e-110),
        )


def test_annealed_population_rejects_nonapolar_log_ratios():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    log_ratios = -np.ones(len(sphere.weights))
    log_ratios[0] += 0.1

    with pytest.raises(ValueError, match="apolar"):
        evaluate_chapter6_spherical_annealed_population(
            sphere,
            molecular_density=0.4,
            log_ratios=log_ratios,
        )


def test_annealed_population_rejects_malformed_sphere_quadrature():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    malformed = replace(sphere, weights=2.0 * sphere.weights)

    with pytest.raises(ValueError, match="weights"):
        evaluate_chapter6_spherical_annealed_population(
            malformed,
            molecular_density=0.4,
            log_ratios=-np.ones(len(sphere.weights)),
        )


def test_annealed_ledger_matches_explicit_fixed_length_reconstruction():
    sphere = chapter6_full_sphere_quadrature(16, 32)
    log_ratios = _generic_apolar_log_ratios(sphere)
    state = evaluate_chapter6_spherical_annealed_state(
        quadrature=sphere,
        molecular_density=0.7,
        log_ratios=log_ratios,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.08,
        maier_saupe_strength=0.3,
        kernel_block_size=64,
    )

    lengths = np.arange(1, 121, dtype=float)
    orientation_resolved = state.population.amplitude * np.exp(
        np.outer(lengths, log_ratios)
    )
    densities = np.einsum(
        "ni,i->n",
        orientation_resolved,
        sphere.weights,
        optimize=False,
    )
    distributions = orientation_resolved / densities[:, None]
    finite = evaluate_chapter6_spherical_free_energy(
        quadrature=sphere,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=distributions,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.08,
        maier_saupe_strength=0.3,
        kernel_block_size=64,
    )

    assert state.stacking_free_energy_density == pytest.approx(
        finite.stacking_free_energy_density,
        abs=3e-13,
    )
    assert state.ideal_free_energy_density == pytest.approx(
        finite.aggregate_mixing_free_energy_density
        + finite.orientational_free_energy_density,
        abs=3e-13,
    )
    assert state.hard_free_energy_density == pytest.approx(
        finite.rod_rod_free_energy_density,
        abs=3e-13,
    )
    assert state.maier_saupe_free_energy_density == pytest.approx(
        finite.maier_saupe_free_energy_density,
        abs=3e-13,
    )
    assert state.free_energy_density == pytest.approx(
        finite.free_energy_density,
        abs=8e-13,
    )


def test_annealed_isotropic_state_closes_exact_mass_action_ledger():
    sphere = chapter6_full_sphere_quadrature(32, 96)
    molecular_density = 0.6
    state = evaluate_chapter6_spherical_annealed_isotropic_state(
        quadrature=sphere,
        molecular_density=molecular_density,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.2,
        maier_saupe_strength=0.3,
        kernel_block_size=96,
    )
    ratio = float(state.population.ratios[0])

    assert np.ptp(state.population.log_ratios) == pytest.approx(0.0)
    assert state.population.aggregate_density == pytest.approx(
        molecular_density * (1.0 - ratio),
        abs=2e-13,
    )
    assert state.amplitude_residual == pytest.approx(0.0, abs=2e-13)
    assert np.linalg.norm(state.total_orientation_tensor) < 2e-14
    assert state.angular_pair_average == pytest.approx(
        np.pi / 4.0,
        abs=2e-5,
    )
    assert state.virial_osmotic_pressure == pytest.approx(
        state.legendre_osmotic_pressure,
        abs=2e-13,
    )
    assert state.pressure_identity_error == pytest.approx(0.0, abs=2e-13)


def _watson_log_ratio_seed(sphere, isotropic_log_ratio, kappa, director):
    axis = np.asarray(director, dtype=float)
    axis /= np.linalg.norm(axis)
    projections = np.einsum(
        "ni,i->n",
        sphere.directions,
        axis,
        optimize=False,
    )
    return isotropic_log_ratio + kappa * (projections**2 - 1.0)


def test_annealed_stationary_solver_closes_discrete_isotropic_root():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    reference = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.4,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.08,
        kernel_block_size=64,
    )
    root = solve_chapter6_spherical_annealed_phase(
        quadrature=sphere,
        molecular_density=0.4,
        initial_log_ratios=reference.population.log_ratios,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.08,
        tolerance=1e-9,
        max_iterations=300,
        initial_mix=0.5,
        minimum_mix=1e-10,
        kernel_block_size=64,
    )

    assert root.stationary
    assert root.status == "stationary"
    assert root.state.max_stationarity_residual < 1e-9
    assert abs(root.state.pressure_identity_error) < 1e-10
    assert root.state.population.tail_gap > 0.0
    assert np.linalg.norm(root.state.total_orientation_tensor) < 2e-4
    assert np.max(
        np.abs(
            root.state.population.log_ratios
            - reference.population.log_ratios
        )
    ) < 2e-4
    assert np.all(np.diff(root.free_energy_history) <= 2e-14)


def test_annealed_stationary_solver_closes_rotated_ordered_root():
    sphere = chapter6_full_sphere_quadrature(14, 28)
    reference = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.5,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        kernel_block_size=64,
    )
    initial = _watson_log_ratio_seed(
        sphere,
        reference.population.log_ratios[0],
        kappa=6.0,
        director=np.array([0.3, -0.4, np.sqrt(0.75)]),
    )
    root = solve_chapter6_spherical_annealed_phase(
        quadrature=sphere,
        molecular_density=0.5,
        initial_log_ratios=initial,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        tolerance=1e-8,
        max_iterations=500,
        initial_mix=0.2,
        minimum_mix=1e-10,
        kernel_block_size=64,
    )

    tensor_eigenvalues = np.linalg.eigvalsh(
        root.state.total_orientation_tensor
    )
    assert root.stationary
    assert root.state.max_stationarity_residual < 1e-8
    assert abs(root.state.pressure_identity_error) < 1e-8
    assert root.state.population.tail_gap > 0.0
    assert tensor_eigenvalues[-1] > 0.2
    assert np.all(np.diff(root.free_energy_history) <= 2e-13)


def test_annealed_stationary_solver_keeps_strong_field_in_log_space():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    reference = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=1.0,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.05,
        maier_saupe_strength=1000.0,
        kernel_block_size=64,
    )
    initial = _watson_log_ratio_seed(
        sphere,
        reference.population.log_ratios[0],
        kappa=16.0,
        director=np.array([0.3, -0.4, np.sqrt(0.75)]),
    )
    root = solve_chapter6_spherical_annealed_phase(
        quadrature=sphere,
        molecular_density=1.0,
        initial_log_ratios=initial,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.05,
        maier_saupe_strength=1000.0,
        tolerance=1e-8,
        max_iterations=700,
        initial_mix=0.1,
        minimum_mix=1e-11,
        kernel_block_size=64,
    )

    assert root.stationary
    assert np.all(np.isfinite(root.state.population.log_ratios))
    assert np.min(root.state.population.log_ratios) < -745.0
    assert root.state.population.tail_gap > 0.0


def test_annealed_stationary_solver_rejects_nonnormalizable_seed():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    with pytest.raises(ValueError, match="strictly negative"):
        solve_chapter6_spherical_annealed_phase(
            quadrature=sphere,
            molecular_density=0.4,
            initial_log_ratios=np.zeros(len(sphere.weights)),
            beta=1.0,
            stacking_energy=0.4,
            rod_diameter=0.08,
        )


def test_annealed_competition_rejects_unstable_isotropic_stationary_root():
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

    assert len(competition.distinct_stationary_indices) >= 2
    tensor_norms = np.linalg.norm(
        competition.tensor_eigenvalues,
        axis=1,
    )
    isotropic_index = int(np.argmin(tensor_norms))
    preferred = competition.preferred_root
    preferred_order = np.linalg.eigvalsh(
        preferred.state.total_orientation_tensor
    )[-1]

    assert competition.sampled_preferred
    assert tensor_norms[isotropic_index] < 1e-10
    assert preferred_order > 0.2
    assert preferred.state.free_energy_density < (
        competition.roots[isotropic_index].state.free_energy_density
    )
    assert competition.minimum_tested_curvatures[isotropic_index] < 0.0
    assert competition.tested_local_minimum
    assert competition.orientation_degeneracy_spread > 1e-3
    assert not competition.angular_degeneracy_converged
    assert competition.status == "sampled_preferred_stationary_root"


def test_annealed_smooth_biaxial_rotation_error_decreases_with_cutoff():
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
    maximum = np.linalg.eigvalsh(tensor)[-1]
    errors = []
    for polar_points, azimuth_points in ((12, 36), (20, 60), (28, 84)):
        sphere = chapter6_full_sphere_quadrature(
            polar_points,
            azimuth_points,
        )
        isotropic = evaluate_chapter6_spherical_annealed_isotropic_state(
            sphere,
            molecular_density=0.5,
            beta=1.0,
            stacking_energy=0.4,
            rod_diameter=0.08,
            maier_saupe_strength=0.3,
            kernel_block_size=96,
        )
        free_energies = []
        for candidate in (tensor, rotated):
            shape = np.einsum(
                "ni,ij,nj->n",
                sphere.directions,
                candidate,
                sphere.directions,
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
            free_energies.append(state.free_energy_density)
        errors.append(abs(free_energies[0] - free_energies[1]))

    assert np.all(np.diff(errors) < 0.0)
    assert errors[-1] < 2e-7


def test_annealed_coexistence_residual_uses_one_thermodynamic_ledger():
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
        kernel_block_size=64,
    )
    isotropic = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.1,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        kernel_block_size=64,
    )
    nematic = competition.preferred_root
    residual = evaluate_chapter6_spherical_annealed_coexistence_residual(
        isotropic,
        nematic,
        competition=competition,
    )

    assert residual.chemical_potential_residual == pytest.approx(
        isotropic.beta_monomer_chemical_potential
        - nematic.state.beta_monomer_chemical_potential
    )
    assert residual.pressure_residual == pytest.approx(
        isotropic.virial_osmotic_pressure
        - nematic.state.virial_osmotic_pressure
    )
    assert residual.nematic_order_parameter > 0.2
    assert residual.tails_normalizable
    assert residual.sampled_preferred

    incompatible = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.1,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.06,
        maier_saupe_strength=40.0,
        kernel_block_size=64,
    )
    with pytest.raises(ValueError, match="same thermodynamic parameters"):
        evaluate_chapter6_spherical_annealed_coexistence_residual(
            incompatible,
            nematic,
        )

    denser_isotropic = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.6,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        kernel_block_size=64,
    )
    with pytest.raises(ValueError, match="nematic density must exceed"):
        evaluate_chapter6_spherical_annealed_coexistence_residual(
            denser_isotropic,
            nematic,
        )

    other_sphere = chapter6_full_sphere_quadrature(10, 20)
    other_isotropic = evaluate_chapter6_spherical_annealed_isotropic_state(
        other_sphere,
        molecular_density=0.1,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        kernel_block_size=64,
    )
    with pytest.raises(ValueError, match="same sphere quadrature"):
        evaluate_chapter6_spherical_annealed_coexistence_residual(
            other_isotropic,
            nematic,
        )

    x, _, z = sphere.directions.T
    l4_texture = x**4 - 6.0 * x**2 * z**2 + z**4
    textured_population = replace(
        isotropic.population,
        log_ratios=isotropic.population.log_ratios + 1e-3 * l4_texture,
    )
    textured_zero_q = replace(isotropic, population=textured_population)
    with pytest.raises(ValueError, match="constant log ratios"):
        evaluate_chapter6_spherical_annealed_coexistence_residual(
            textured_zero_q,
            nematic,
        )

    other_competition = classify_chapter6_spherical_annealed_competing_roots(
        quadrature=sphere,
        molecular_density=0.4,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.05,
        maier_saupe_strength=40.0,
        seed_concentration=6.0,
        tolerance=1e-8,
        max_iterations=500,
        initial_mix=0.2,
        minimum_mix=1e-10,
        kernel_block_size=64,
    )
    with pytest.raises(ValueError, match="classify the supplied nematic"):
        evaluate_chapter6_spherical_annealed_coexistence_residual(
            isotropic,
            nematic,
            competition=other_competition,
        )


def test_rigid_annealed_stationary_samples_report_no_pressure_sign_change():
    sphere = chapter6_full_sphere_quadrature(12, 36)
    reference = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.85,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=1.0,
        kernel_block_size=72,
    )
    z = sphere.directions[:, 2]
    initial = (
        reference.population.log_ratios[0]
        + 5.0 * (z**2 - np.max(z**2))
    )
    scan = scan_chapter6_spherical_annealed_coexistence_bracket(
        quadrature=sphere,
        nematic_molecular_densities=np.array([0.85, 0.75, 0.68, 0.65]),
        initial_nematic_log_ratios=initial,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=1.0,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-7,
        phase_max_iterations=1800,
        initial_mix=0.06,
        minimum_mix=1e-12,
        kernel_block_size=72,
    )

    assert len(scan.valid_points) == 4
    assert np.max(
        np.abs(
            [
                point.residual.chemical_potential_residual
                for point in scan.valid_points
            ]
        )
    ) < 2e-11
    assert all(
        point.residual.pressure_residual > 0.0
        for point in scan.valid_points
    )
    assert all(
        point.residual.tails_normalizable for point in scan.valid_points
    )
    assert not scan.pressure_bracket_found
    assert scan.status == "pressure_bracket_not_found_on_stationary_samples"


def test_annealed_branch_scan_distinguishes_missing_valid_samples():
    sphere = chapter6_full_sphere_quadrature(8, 16)
    reference = evaluate_chapter6_spherical_annealed_isotropic_state(
        sphere,
        molecular_density=0.2,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=1.0,
        kernel_block_size=64,
    )
    scan = scan_chapter6_spherical_annealed_coexistence_bracket(
        quadrature=sphere,
        nematic_molecular_densities=np.array([0.2, 0.1]),
        initial_nematic_log_ratios=reference.population.log_ratios,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=1.0,
        phase_tolerance=1e-9,
        phase_max_iterations=20,
        initial_mix=0.2,
        minimum_mix=1e-12,
        kernel_block_size=64,
    )

    assert len(scan.valid_points) == 0
    assert not scan.pressure_bracket_found
    assert scan.status == "insufficient_valid_stationary_samples"


def test_full_sphere_annealed_reproduction_reports_bounded_no_bracket_result():
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{root / 'src'}:{root}"
    completed = subprocess.run(
        [sys.executable, "scripts/check_chapter6_spherical_annealed.py"],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "exact_infinite_population=1" in completed.stdout
    assert "fixed_length_reconstruction=1" in completed.stdout
    assert "stationary_thermodynamics=1" in completed.stdout
    assert "unstable_isotropic_rejected=1" in completed.stdout
    assert "smooth_rotation_cutoff=1" in completed.stdout
    assert "rigid_stationary_sample_pressure_sign=1" in completed.stdout
    assert (
        "check=passed: exact-infinite full-sphere rigid stationary samples "
        "show no pressure sign change on the tested window"
        in completed.stdout
    )

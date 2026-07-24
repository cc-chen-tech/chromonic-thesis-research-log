import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_phase,
)
from chromonic.chapter6_spherical_annealed import (
    evaluate_chapter6_spherical_annealed_isotropic_state,
    evaluate_chapter6_spherical_annealed_population,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    _adjacent_spherical_wlc_pressure_sign_changes,
    _shifted_divided_difference,
    chapter6_real_apolar_wlc_basis,
    chapter6_spherical_wlc_geometry,
    classify_chapter6_spherical_wlc_competing_roots,
    evaluate_chapter6_spherical_wlc_coexistence_point,
    evaluate_chapter6_spherical_wlc_propagator,
    evaluate_chapter6_spherical_wlc_population,
    evaluate_chapter6_spherical_wlc_isotropic_state,
    evaluate_chapter6_spherical_wlc_length_fractionation,
    evaluate_chapter6_spherical_wlc_lever_rule,
    evaluate_chapter6_spherical_wlc_phase_residual,
    evaluate_chapter6_spherical_wlc_reduced_state,
    solve_chapter6_spherical_wlc_phase,
    scan_chapter6_spherical_wlc_coexistence_bracket,
    solve_chapter6_spherical_wlc_coexistence,
)
from chromonic.odf import onsager_legendre_eigenvalue


def test_real_apolar_wlc_basis_closes_normalization_and_known_y22():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    assert basis.mode_degrees.tolist() == [0] + [2] * 5 + [4] * 9
    assert basis.mode_orders.tolist() == (
        [0] + list(range(-2, 3)) + list(range(-4, 5))
    )
    assert np.max(
        np.abs(basis.gram_matrix - np.eye(len(basis.mode_degrees)))
    ) < 2e-12
    assert np.max(
        np.abs(
            basis.basis_values[:, sphere.antipodal_indices]
            - basis.basis_values
        )
    ) < 2e-12
    assert np.max(np.abs(basis.basis_values[0] - 1.0)) < 2e-14

    y22_index = int(
        np.flatnonzero(
            (basis.mode_degrees == 2) & (basis.mode_orders == 2)
        )[0]
    )
    x, y, _ = sphere.directions.T
    expected_y22 = 0.5 * np.sqrt(15.0) * (x**2 - y**2)
    assert np.max(
        np.abs(basis.basis_values[y22_index] - expected_y22)
    ) < 2e-13


def test_real_apolar_wlc_gaunt_and_onsager_spectra_have_full_degeneracy():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    assert np.max(
        np.abs(basis.gaunt_tensors[0] - np.eye(len(basis.mode_degrees)))
    ) < 2e-12
    direct = np.einsum(
        "x,ax,bx,cx->abc",
        sphere.weights,
        basis.basis_values,
        basis.basis_values,
        basis.basis_values,
        optimize=True,
    )
    assert np.max(np.abs(basis.gaunt_tensors - direct)) < 3e-13
    for degree in (0, 2, 4):
        selected = basis.mode_degrees == degree
        assert np.count_nonzero(selected) == 2 * degree + 1
        assert np.all(
            basis.onsager_eigenvalues[selected]
            == pytest.approx(onsager_legendre_eigenvalue(degree))
        )


@pytest.mark.parametrize(
    ("maximum_degree", "polar_points", "azimuth_points", "message"),
    [
        (-2, 20, 48, "maximum_degree"),
        (3, 20, 48, "maximum_degree"),
        (8, 4, 8, "underresolved"),
    ],
)
def test_real_apolar_wlc_basis_rejects_invalid_or_underresolved_controls(
    maximum_degree,
    polar_points,
    azimuth_points,
    message,
):
    sphere = chapter6_full_sphere_quadrature(polar_points, azimuth_points)
    with pytest.raises((TypeError, ValueError), match=message):
        chapter6_real_apolar_wlc_basis(maximum_degree, sphere)


def test_full_sphere_wlc_propagator_reduces_exactly_to_axisymmetric_block():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    spherical_basis = chapter6_real_apolar_wlc_basis(4, sphere)
    axisymmetric_basis = even_legendre_wlc_basis(4, 48)
    axisymmetric_field = np.array([-0.8, 0.1])
    spherical_field = np.zeros(len(spherical_basis.mode_degrees) - 1)
    spherical_field[spherical_basis.axisymmetric_indices[1:] - 1] = (
        axisymmetric_field
    )
    lengths = np.array([1.0, 2.0, 5.0])

    spherical = evaluate_chapter6_spherical_wlc_propagator(
        spherical_basis,
        lengths=lengths,
        field_coefficients=spherical_field,
        persistence_length=7.0,
    )
    axisymmetric = evaluate_chapter5_wlc_propagator(
        axisymmetric_basis,
        lengths=lengths,
        field_coefficients=axisymmetric_field,
        persistence_length=7.0,
    )
    indices = spherical_basis.axisymmetric_indices
    nonaxisymmetric = spherical_basis.mode_orders != 0

    assert np.max(
        np.abs(
            spherical.generator[np.ix_(indices, indices)]
            - axisymmetric.generator
        )
    ) < 3e-13
    assert np.allclose(
        spherical.log_partition_factors,
        axisymmetric.log_partition_factors,
        rtol=2e-13,
        atol=2e-13,
    )
    assert np.allclose(
        spherical.segment_harmonic_coefficients[:, indices],
        axisymmetric.segment_odf_coefficients,
        rtol=2e-12,
        atol=2e-13,
    )
    assert np.max(
        np.abs(
            spherical.segment_harmonic_coefficients[:, nonaxisymmetric]
        )
    ) < 2e-13


def test_full_sphere_wlc_zero_field_keeps_rotational_diffusion_degeneracy():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    persistence = 6.0
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis,
        lengths=np.array([1.0]),
        field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
        persistence_length=persistence,
    )

    expected = -basis.mode_degrees * (basis.mode_degrees + 1.0) / (
        2.0 * persistence
    )
    assert np.allclose(
        np.sort(propagator.eigenvalues),
        np.sort(expected),
        rtol=0.0,
        atol=2e-14,
    )
    for degree in (0, 2, 4):
        value = -degree * (degree + 1.0) / (2.0 * persistence)
        assert np.count_nonzero(np.isclose(propagator.eigenvalues, value)) == (
            2 * degree + 1
        )


def test_wlc_long_contour_divided_difference_resolves_near_degenerate_pair():
    eigenvalues = np.array([-1e-12, -2e-12])
    contour_length = 1e12
    dominant = float(np.max(eigenvalues))
    divided = _shifted_divided_difference(
        eigenvalues,
        contour_length,
        dominant,
    )
    gap = abs(eigenvalues[0] - eigenvalues[1])
    expected = (
        np.exp(contour_length * (max(eigenvalues) - dominant))
        * (-np.expm1(-contour_length * gap))
        / gap
    )

    assert divided[0, 1] == pytest.approx(expected, rel=2e-15)
    assert divided[1, 0] == pytest.approx(expected, rel=2e-15)
    assert divided[0, 0] == pytest.approx(contour_length, rel=2e-15)


@pytest.mark.parametrize(
    ("lengths", "field_size", "persistence", "message"),
    [
        (np.array([1.0, 1.0]), 14, 5.0, "strictly increasing"),
        (np.array([1.0]), 13, 5.0, "field_coefficients"),
        (np.array([1.0]), 14, 0.0, "persistence_length"),
    ],
)
def test_full_sphere_wlc_propagator_rejects_invalid_controls(
    lengths,
    field_size,
    persistence,
    message,
):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    with pytest.raises(ValueError, match=message):
        evaluate_chapter6_spherical_wlc_propagator(
            basis,
            lengths=lengths,
            field_coefficients=np.zeros(field_size),
            persistence_length=persistence,
        )


def test_full_sphere_wlc_population_matches_explicit_all_mode_length_sum():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    field = np.zeros(len(basis.mode_degrees) - 1)
    field[0:5] = np.array([0.1, -0.05, -0.8, 0.04, -0.2])
    field[5:9] = np.array([0.01, -0.015, 0.02, -0.01])
    lengths = np.arange(1, 501, dtype=float)
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis,
        lengths=lengths,
        field_coefficients=field,
        persistence_length=7.0,
    )
    target_density = 0.7
    lambda_effective = 2.0
    population = evaluate_chapter6_spherical_wlc_population(
        propagator,
        molecular_density=target_density,
        lambda_effective=lambda_effective,
    )

    raw_counts = np.exp(
        propagator.log_partition_factors - lambda_effective * lengths
    )
    raw_mass = float(np.dot(lengths, raw_counts))
    amplitude = target_density / raw_mass
    molecular_weights = amplitude * lengths * raw_counts
    explicit_modes = np.einsum(
        "n,na->a",
        molecular_weights,
        propagator.segment_harmonic_coefficients,
        optimize=False,
    )

    assert population.amplitude == pytest.approx(amplitude, rel=3e-14)
    assert population.aggregate_density == pytest.approx(
        amplitude * np.sum(raw_counts),
        rel=3e-14,
    )
    assert population.molecular_density == pytest.approx(
        target_density,
        rel=3e-14,
    )
    assert population.second_length_moment == pytest.approx(
        amplitude * np.dot(lengths**2, raw_counts),
        rel=3e-14,
    )
    assert np.allclose(
        population.molecular_harmonic_densities,
        explicit_modes,
        rtol=3e-12,
        atol=3e-13,
    )
    assert population.molecular_harmonic_densities[0] == pytest.approx(
        target_density,
        rel=3e-14,
    )
    assert population.tail_exponent < 0.0


def test_full_sphere_wlc_population_rejects_open_or_unrepresentable_tail():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis,
        lengths=np.array([1.0]),
        field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
        persistence_length=7.0,
    )

    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter6_spherical_wlc_population(
            propagator,
            molecular_density=0.7,
            lambda_effective=0.0,
        )
    with pytest.raises(ValueError, match="not representable"):
        evaluate_chapter6_spherical_wlc_population(
            propagator,
            molecular_density=0.7,
            lambda_effective=1e-110,
        )
    with pytest.raises(ValueError, match="not representable"):
        evaluate_chapter6_spherical_wlc_population(
            propagator,
            molecular_density=1e308,
            lambda_effective=1.0,
        )


@pytest.mark.parametrize("persistence_length", [0.5, 7.0, 1000.0])
def test_full_sphere_wlc_isotropic_state_matches_rigid_ledger_with_cutoff_error(
    persistence_length,
):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    geometry = chapter6_spherical_wlc_geometry(rod_diameter=0.2)
    wlc = evaluate_chapter6_spherical_wlc_isotropic_state(
        basis=basis,
        molecular_density=0.6,
        beta=1.0,
        stacking_energy=0.4,
        geometry=geometry,
        persistence_length=persistence_length,
        maier_saupe_strength=0.3,
    )
    rigid = evaluate_chapter6_spherical_annealed_isotropic_state(
        quadrature=sphere,
        molecular_density=0.6,
        beta=1.0,
        stacking_energy=0.4,
        rod_diameter=0.2,
        maier_saupe_strength=0.3,
        kernel_block_size=96,
    )
    state = wlc.state

    assert wlc.max_abs_residual < 3e-12
    assert state.population.aggregate_density == pytest.approx(
        rigid.population.aggregate_density,
        abs=3e-13,
    )
    assert state.population.mean_length == pytest.approx(
        rigid.population.mean_length,
        abs=3e-13,
    )
    assert state.physical_lambda == pytest.approx(
        rigid.lambda_multiplier,
        abs=3e-5,
    )
    assert state.angular_hard_free_energy_density == pytest.approx(
        0.2 * 0.6**2 * np.pi / 4.0,
        abs=3e-14,
    )
    assert state.physical_lambda == pytest.approx(
        state.lambda_effective
        - geometry.aggregate_molecular_coefficient
        * state.population.aggregate_density
        - 2.0 * geometry.angular_excluded_scale * 0.6 * np.pi / 4.0,
        abs=3e-14,
    )
    assert state.ideal_stacking_free_energy_density == pytest.approx(
        rigid.stacking_free_energy_density + rigid.ideal_free_energy_density,
        abs=3e-12,
    )
    assert state.hard_free_energy_density == pytest.approx(
        rigid.hard_free_energy_density,
        abs=1e-5,
    )
    assert state.maier_saupe_free_energy_density == pytest.approx(
        rigid.maier_saupe_free_energy_density,
        abs=3e-13,
    )
    assert state.free_energy_density == pytest.approx(
        rigid.free_energy_density,
        abs=1e-5,
    )
    assert state.virial_osmotic_pressure == pytest.approx(
        rigid.virial_osmotic_pressure,
        abs=1e-5,
    )
    assert abs(state.pressure_identity_error) < 3e-12


def test_full_sphere_wlc_zero_endcap_ledger_matches_axisymmetric_wlc_root():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    spherical_basis = chapter6_real_apolar_wlc_basis(4, sphere)
    axisymmetric_basis = even_legendre_wlc_basis(4, 48)
    axisymmetric = solve_chapter5_wlc_infinite_phase(
        basis=axisymmetric_basis,
        molecular_density=2.75,
        initial_field_coefficients=np.array([-1.2, 0.1]),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=0.7,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=80,
        maier_saupe_strength=0.4,
    )
    assert axisymmetric.converged
    full_field = np.zeros(len(spherical_basis.mode_degrees) - 1)
    full_field[spherical_basis.axisymmetric_indices[1:] - 1] = (
        axisymmetric.result.state.field_coefficients
    )
    geometry = Chapter6SphericalWLCGeometry(
        aggregate_molecular_coefficient=0.0,
        aggregate_aggregate_coefficient=0.0,
        angular_excluded_scale=0.7,
    )
    spherical = evaluate_chapter6_spherical_wlc_phase_residual(
        basis=spherical_basis,
        molecular_density=2.75,
        field_coefficients=full_field,
        lambda_effective=axisymmetric.result.lambda_effective,
        beta=1.0,
        stacking_energy=0.3,
        geometry=geometry,
        persistence_length=10.0,
        maier_saupe_strength=0.4,
    )
    full_indices = spherical_basis.axisymmetric_indices

    assert spherical.max_abs_residual < 3e-10
    assert np.allclose(
        spherical.state.segment_harmonic_coefficients[full_indices],
        axisymmetric.result.state.total_segment_odf_coefficients,
        rtol=3e-11,
        atol=3e-12,
    )
    assert spherical.state.physical_lambda == pytest.approx(
        axisymmetric.result.physical_lambda,
        abs=3e-11,
    )
    assert spherical.state.free_energy_density == pytest.approx(
        axisymmetric.result.state.free_energy_density,
        abs=5e-10,
    )
    assert spherical.state.virial_osmotic_pressure == pytest.approx(
        axisymmetric.result.state.osmotic_pressure,
        abs=5e-10,
    )
    assert abs(spherical.state.pressure_identity_error) < 5e-10


def _rotated_quadrupolar_field(basis, concentration, director=None):
    if director is None:
        director = np.array([0.3, -0.4, np.sqrt(0.75)])
    axis = np.asarray(director, dtype=float)
    axis /= np.linalg.norm(axis)
    projections = np.einsum(
        "ni,i->n",
        basis.quadrature.directions,
        axis,
        optimize=False,
    )
    shape = projections**2 - 1.0 / 3.0
    coefficients = np.einsum(
        "ax,x,x->a",
        basis.basis_values,
        shape,
        basis.quadrature.weights,
        optimize=True,
    )
    return -float(concentration) * coefficients[1:]


def test_full_sphere_wlc_solver_closes_isotropic_stationary_state():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    geometry = chapter6_spherical_wlc_geometry(rod_diameter=0.2)
    reference = evaluate_chapter6_spherical_wlc_isotropic_state(
        basis=basis,
        molecular_density=0.6,
        beta=1.0,
        stacking_energy=0.4,
        geometry=geometry,
        persistence_length=7.0,
        maier_saupe_strength=0.3,
    )
    root = solve_chapter6_spherical_wlc_phase(
        basis=basis,
        molecular_density=0.6,
        initial_field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
        initial_lambda_effective=reference.state.lambda_effective,
        beta=1.0,
        stacking_energy=0.4,
        geometry=geometry,
        persistence_length=7.0,
        maier_saupe_strength=0.3,
        tolerance=1e-10,
        max_iterations=20,
        require_ordered=False,
    )

    assert root.stationary
    assert root.status == "spherical_wlc_phase_stationary"
    assert root.result.max_abs_residual < 1e-10
    assert root.result.state.second_rank_order_norm < 1e-12
    assert abs(root.result.state.pressure_identity_error) < 1e-10
    assert root.result.state.population.tail_exponent < 0.0


def test_full_sphere_wlc_solver_closes_rotated_ordered_stationary_state():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    geometry = chapter6_spherical_wlc_geometry(rod_diameter=0.05)
    initial_field = _rotated_quadrupolar_field(basis, concentration=12.0)
    initial_propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis,
        lengths=np.array([1.0]),
        field_coefficients=initial_field,
        persistence_length=10.0,
    )
    root = solve_chapter6_spherical_wlc_phase(
        basis=basis,
        molecular_density=0.5,
        initial_field_coefficients=initial_field,
        initial_lambda_effective=initial_propagator.dominant_eigenvalue + 1.0,
        beta=1.0,
        stacking_energy=0.4,
        geometry=geometry,
        persistence_length=10.0,
        maier_saupe_strength=40.0,
        tolerance=1e-8,
        max_iterations=80,
        finite_difference_step=1e-5,
        require_ordered=True,
    )
    nonaxisymmetric_l2 = (
        (basis.mode_degrees[1:] == 2) & (basis.mode_orders[1:] != 0)
    )

    assert root.stationary
    assert root.result.max_abs_residual < 1e-8
    assert root.result.state.second_rank_order_norm > 0.2
    assert np.linalg.norm(
        root.result.state.field_coefficients[nonaxisymmetric_l2]
    ) > 0.1
    assert root.result.state.population.tail_exponent < 0.0
    assert abs(root.result.state.pressure_identity_error) < 1e-8


def test_full_sphere_wlc_ordered_scalar_thermodynamics_are_rotation_covariant():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    geometry = chapter6_spherical_wlc_geometry(rod_diameter=0.05)
    roots = []
    for director in (
        np.array([0.0, 0.0, 1.0]),
        np.array([0.3, -0.4, np.sqrt(0.75)]),
    ):
        field = _rotated_quadrupolar_field(
            basis,
            concentration=12.0,
            director=director,
        )
        propagator = evaluate_chapter6_spherical_wlc_propagator(
            basis,
            lengths=np.array([1.0]),
            field_coefficients=field,
            persistence_length=10.0,
        )
        roots.append(
            solve_chapter6_spherical_wlc_phase(
                basis=basis,
                molecular_density=0.5,
                initial_field_coefficients=field,
                initial_lambda_effective=(
                    propagator.dominant_eigenvalue + 1.0
                ),
                beta=1.0,
                stacking_energy=0.4,
                geometry=geometry,
                persistence_length=10.0,
                maier_saupe_strength=40.0,
                tolerance=1e-8,
                max_iterations=80,
                finite_difference_step=1e-5,
                require_ordered=True,
            )
        )
    first, second = (root.result.state for root in roots)

    assert all(root.stationary for root in roots)
    assert first.free_energy_density == pytest.approx(
        second.free_energy_density,
        abs=1e-10,
    )
    assert first.virial_osmotic_pressure == pytest.approx(
        second.virial_osmotic_pressure,
        abs=1e-10,
    )
    assert first.second_rank_order_norm == pytest.approx(
        second.second_rank_order_norm,
        abs=1e-10,
    )
    assert first.population.tail_exponent == pytest.approx(
        second.population.tail_exponent,
        abs=1e-10,
    )


def test_full_sphere_wlc_population_approaches_rigid_geometric_limit():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    x, y, _ = sphere.directions.T
    director = np.array([0.3, -0.4, np.sqrt(0.75)])
    projections = np.einsum(
        "ni,i->n",
        sphere.directions,
        director,
        optimize=False,
    )
    field_values = (
        -0.8 * (projections**2 - 1.0 / 3.0)
        + 0.12 * (x**4 - 6.0 * x**2 * y**2 + y**4)
    )
    molecular_density = 0.7
    lambda_effective = 1.5
    rigid = evaluate_chapter6_spherical_annealed_population(
        sphere,
        molecular_density=molecular_density,
        log_ratios=-lambda_effective - field_values,
    )
    errors = []
    for maximum_degree, persistence_length in (
        (2, 5.0),
        (4, 50.0),
        (6, 5000.0),
    ):
        basis = chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
        field_coefficients = np.einsum(
            "ax,x,x->a",
            basis.basis_values,
            field_values,
            sphere.weights,
            optimize=True,
        )
        propagator = evaluate_chapter6_spherical_wlc_propagator(
            basis,
            lengths=np.array([1.0]),
            field_coefficients=field_coefficients[1:],
            persistence_length=persistence_length,
        )
        population = evaluate_chapter6_spherical_wlc_population(
            propagator,
            molecular_density=molecular_density,
            lambda_effective=lambda_effective,
        )
        rigid_modes = np.einsum(
            "ax,x,x->a",
            basis.basis_values,
            rigid.molecular_orientation_density,
            sphere.weights,
            optimize=True,
        ) / molecular_density
        errors.append(
            max(
                abs(population.aggregate_density - rigid.aggregate_density),
                np.max(
                    np.abs(
                        population.segment_harmonic_coefficients[:6]
                        - rigid_modes[:6]
                    )
                ),
            )
        )

    assert np.all(np.diff(errors) < 0.0)
    assert errors[-1] < 3e-4


def test_full_sphere_wlc_reproduction_reports_all_bounded_gates():
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{root / 'src'}:{root}"
    completed = subprocess.run(
        [sys.executable, "scripts/check_chapter6_spherical_wlc.py"],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "basis_normalization=1" in completed.stdout
    assert "axisymmetric_projection=1" in completed.stdout
    assert "exact_infinite_length_sum=1" in completed.stdout
    assert "isotropic_spherocylinder_limit=1" in completed.stdout
    assert "ordered_stationarity=1" in completed.stdout
    assert "rotation_covariance=1" in completed.stdout
    assert "rigid_limit_trend=1" in completed.stdout
    assert "angular_cutoff_reported=1" in completed.stdout
    assert "pressure_identity=1" in completed.stdout
    assert (
        "check=passed: homogeneous full-sphere annealed WLC closure is "
        "finite-modal and exact in aggregate length"
        in completed.stdout
    )


def test_full_sphere_wlc_coexistence_reproduction_reports_bounded_claims():
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{root / 'src'}:{root}"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/check_chapter6_spherical_wlc_coexistence.py",
            "--quick",
        ],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "degree4_axisymmetric_benchmark=1" in completed.stdout
    assert "coexistence_gates=1" in completed.stdout
    assert "length_fractionation=1" in completed.stdout
    assert "lever_rule=1" in completed.stdout
    assert "degree8_modal_check=skipped_in_quick_mode" in completed.stdout
    assert "modal_cutoff_reported=0" in completed.stdout
    assert "finite_geometry_bounded_status=1" in completed.stdout
    assert "finite_geometry_root_claimed=0" in completed.stdout
    assert (
        "check=passed: quick full-sphere WLC coexistence gates pass; "
        "degree-8 modal reproduction was skipped"
        in completed.stdout
    )


@pytest.mark.parametrize("seed_kind", ["isotropic", "uniaxial", "biaxial"])
def test_full_sphere_wlc_reduced_state_eliminates_activity(seed_kind):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    if seed_kind == "isotropic":
        field = np.zeros(len(basis.mode_degrees) - 1)
    elif seed_kind == "uniaxial":
        field = _rotated_quadrupolar_field(basis, concentration=6.0)
    else:
        x, y, z = sphere.directions.T
        shape = x**2 - y**2 + 0.3 * x * z - 0.2 * y * z
        coefficients = np.einsum(
            "ax,x,x->a",
            basis.basis_values,
            shape,
            sphere.weights,
            optimize=True,
        )
        field = -4.0 * coefficients[1:]
    reduced = evaluate_chapter6_spherical_wlc_reduced_state(
        basis=basis,
        molecular_density=0.5,
        field_coefficients=field,
        beta=1.0,
        stacking_energy=0.4,
        geometry=chapter6_spherical_wlc_geometry(0.05),
        persistence_length=10.0,
        maier_saupe_strength=40.0,
        activity_tolerance=1e-11,
    )

    assert reduced.activity_closed
    assert reduced.status == "spherical_wlc_activity_eliminated"
    assert abs(reduced.result.activity_residual) < 1e-11
    assert reduced.result.state.population.molecular_density == pytest.approx(
        0.5,
        abs=2e-14,
    )
    assert reduced.result.state.population.tail_exponent < 0.0
    assert reduced.lower_lambda < reduced.result.state.lambda_effective
    assert reduced.result.state.lambda_effective < reduced.upper_lambda


def test_full_sphere_wlc_competition_rejects_unstable_isotropic_root():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    competition = classify_chapter6_spherical_wlc_competing_roots(
        basis=basis,
        molecular_density=0.5,
        beta=1.0,
        stacking_energy=0.4,
        geometry=chapter6_spherical_wlc_geometry(0.05),
        persistence_length=10.0,
        maier_saupe_strength=10.0,
        seed_concentration=12.0,
        phase_tolerance=1e-8,
        phase_max_iterations=80,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )
    order_norms = np.array(
        [root.result.state.second_rank_order_norm for root in competition.roots]
    )
    isotropic_index = int(np.argmin(order_norms))
    preferred = competition.preferred_root
    ordered_indices = np.flatnonzero(order_norms > 0.2)
    ordered_free_energies = np.array(
        [
            competition.roots[index].result.state.free_energy_density
            for index in ordered_indices
        ]
    )
    ordered_pressures = np.array(
        [
            competition.roots[index].result.state.virial_osmotic_pressure
            for index in ordered_indices
        ]
    )
    ordered_stability_spectra = competition.reduced_hessian_eigenvalues[
        ordered_indices
    ]

    assert len(competition.distinct_stationary_indices) >= 2
    assert order_norms[isotropic_index] < 1e-8
    assert competition.minimum_tested_curvatures[isotropic_index] < 0.0
    assert preferred.result.state.second_rank_order_norm > 0.2
    assert preferred.result.state.free_energy_density < (
        competition.roots[isotropic_index].result.state.free_energy_density
    )
    assert np.ptp(ordered_free_energies) < 5e-12
    assert np.ptp(ordered_pressures) < 2e-9
    assert np.max(np.ptp(ordered_stability_spectra, axis=0)) < 3e-8
    assert np.max(
        competition.reduced_hessian_symmetry_errors[ordered_indices]
    ) < 2e-8
    direction = np.arange(
        1.0,
        len(preferred.result.state.field_coefficients) + 1.0,
    )
    direction /= np.linalg.norm(direction)
    delta = 2e-4
    state = preferred.result.state
    reduced_arguments = dict(
        basis=basis,
        molecular_density=state.target_molecular_density,
        beta=state.beta,
        stacking_energy=state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        maier_saupe_strength=state.maier_saupe_strength,
    )
    base = evaluate_chapter6_spherical_wlc_reduced_state(
        field_coefficients=state.field_coefficients,
        **reduced_arguments,
    ).result.state.free_energy_density
    plus = evaluate_chapter6_spherical_wlc_reduced_state(
        field_coefficients=state.field_coefficients + delta * direction,
        **reduced_arguments,
    ).result.state.free_energy_density
    minus = evaluate_chapter6_spherical_wlc_reduced_state(
        field_coefficients=state.field_coefficients - delta * direction,
        **reduced_arguments,
    ).result.state.free_energy_density
    direct_curvature = (plus + minus - 2.0 * base) / delta**2
    response_curvature = float(
        np.einsum(
            "i,ij,j->",
            direction,
            competition.reduced_hessians[competition.preferred_index],
            direction,
            optimize=False,
        )
    )
    assert direct_curvature == pytest.approx(response_curvature, abs=2e-6)
    assert competition.sampled_preferred
    assert competition.tested_local_minimum
    assert competition.status == "sampled_preferred_spherical_wlc_root"


def test_full_sphere_wlc_competition_reports_insufficient_distinct_roots():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    competition = classify_chapter6_spherical_wlc_competing_roots(
        basis=basis,
        molecular_density=0.5,
        beta=1.0,
        stacking_energy=0.4,
        geometry=chapter6_spherical_wlc_geometry(0.05),
        persistence_length=10.0,
        maier_saupe_strength=5.0,
        seed_concentration=12.0,
        phase_tolerance=1e-8,
        phase_max_iterations=80,
    )

    assert len(competition.distinct_stationary_indices) == 1
    assert competition.status == "insufficient_distinct_spherical_wlc_roots"


def test_full_sphere_wlc_coexistence_point_eliminates_physical_multiplier():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    competition = classify_chapter6_spherical_wlc_competing_roots(
        basis=basis,
        molecular_density=2.26104455,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
    )
    point = evaluate_chapter6_spherical_wlc_coexistence_point(
        nematic=competition.preferred_root,
        competition=competition,
        isotropic_density_tolerance=1e-12,
        order_threshold=1e-3,
    )
    isotropic = point.isotropic.state
    nematic = point.nematic.result.state

    assert abs(point.multiplier_residual) < 2e-11
    assert isotropic.physical_lambda == pytest.approx(
        nematic.physical_lambda,
        abs=2e-11,
    )
    assert point.pressure_residual == pytest.approx(
        isotropic.virial_osmotic_pressure
        - nematic.virial_osmotic_pressure,
        abs=1e-14,
    )
    assert isotropic.target_molecular_density < nematic.target_molecular_density
    assert point.nematic_order_parameter > 0.5
    assert isotropic.population.tail_exponent < 0.0
    assert nematic.population.tail_exponent < 0.0
    assert point.tails_normalizable
    assert point.sampled_preferred
    assert point.tested_local_minimum


def test_full_sphere_wlc_pressure_bracket_cannot_skip_invalid_sample():
    changes = _adjacent_spherical_wlc_pressure_sign_changes(
        valid=np.array([True, False, True, True]),
        pressure_residuals=np.array([-0.3, np.nan, 0.2, -0.1]),
    )

    assert changes == ((2, 3),)


def test_full_sphere_wlc_coexistence_scan_requires_decreasing_densities():
    sphere = chapter6_full_sphere_quadrature(12, 24)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)

    with pytest.raises(ValueError, match="strictly decreasing"):
        scan_chapter6_spherical_wlc_coexistence_bracket(
            basis=basis,
            nematic_molecular_densities=np.array([2.0, 2.1]),
            beta=1.0,
            stacking_energy=0.3,
            geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
            persistence_length=10.0,
            maier_saupe_strength=0.4,
        )


def test_full_sphere_wlc_coexistence_scan_finds_adjacent_pressure_bracket():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    scan = scan_chapter6_spherical_wlc_coexistence_bracket(
        basis=basis,
        nematic_molecular_densities=np.array([2.5, 2.3, 2.1]),
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
    )
    pressures = np.array(
        [point.residual.pressure_residual for point in scan.points]
    )

    assert all(point.valid for point in scan.points)
    assert scan.points[1].nematic is scan.points[1].competition.roots[-1]
    assert scan.points[2].nematic is scan.points[2].competition.roots[-1]
    assert pressures[0] < 0.0
    assert pressures[1] < 0.0 < pressures[2]
    assert scan.pressure_sign_change_indices == ((1, 2),)
    assert scan.pressure_bracket_found
    assert scan.status == (
        "pressure_bracket_found_between_adjacent_stationary_samples"
    )


@pytest.fixture(scope="module")
def degree_four_wlc_coexistence_root():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(4, sphere)
    scan = scan_chapter6_spherical_wlc_coexistence_bracket(
        basis=basis,
        nematic_molecular_densities=np.array([2.3, 2.1]),
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
    )
    return solve_chapter6_spherical_wlc_coexistence(
        scan=scan,
        coexistence_tolerance=3e-10,
        phase_tolerance=1e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=60,
    )


def test_full_sphere_wlc_coexistence_recovers_degree_four_axisymmetric_binodal(
    degree_four_wlc_coexistence_root,
):
    root = degree_four_wlc_coexistence_root
    result = root.result

    assert root.converged
    assert root.max_branch_signature_step < 0.35
    assert result.max_abs_residual < 2e-8
    assert result.isotropic.state.target_molecular_density == pytest.approx(
        1.66925449,
        abs=3e-7,
    )
    assert result.nematic.result.state.target_molecular_density == pytest.approx(
        2.26104370,
        abs=3e-7,
    )
    assert result.sampled_preferred
    assert result.tested_local_minimum
    assert result.tails_normalizable
    assert result.nematic_order_parameter > 0.6


def test_full_sphere_wlc_length_fractionation_reconstructs_exact_moments(
    degree_four_wlc_coexistence_root,
):
    root = degree_four_wlc_coexistence_root
    lengths = np.arange(1, 201)
    fractionation = evaluate_chapter6_spherical_wlc_length_fractionation(
        coexistence=root,
        lengths=lengths,
    )
    isotropic = root.result.isotropic.state
    nematic = root.result.nematic.result.state

    for state, number_densities in (
        (isotropic, fractionation.isotropic_number_densities),
        (nematic, fractionation.nematic_number_densities),
    ):
        propagator = evaluate_chapter6_spherical_wlc_propagator(
            basis=state.basis,
            lengths=lengths,
            field_coefficients=state.field_coefficients,
            persistence_length=state.propagator.persistence_length,
        )
        explicit = state.population.amplitude * np.exp(
            propagator.log_partition_factors
            - state.lambda_effective * lengths
        )
        assert np.allclose(number_densities, explicit, rtol=2e-13, atol=0.0)

    assert fractionation.isotropic_aggregate_reconstruction_error < 2e-12
    assert fractionation.nematic_aggregate_reconstruction_error < 2e-12
    assert fractionation.isotropic_molecular_reconstruction_error < 2e-12
    assert fractionation.nematic_molecular_reconstruction_error < 2e-12
    assert fractionation.mean_length_ratio > 1.0
    assert fractionation.tail_enrichment_exponent > 0.0
    assert fractionation.enrichment_ratios[-1] > fractionation.enrichment_ratios[0]
    assert fractionation.first_enriched_length is not None


def test_full_sphere_wlc_lever_rule_reconstructs_parent_density(
    degree_four_wlc_coexistence_root,
):
    root = degree_four_wlc_coexistence_root
    isotropic_density = root.result.isotropic.state.target_molecular_density
    nematic_density = root.result.nematic.result.state.target_molecular_density
    midpoint_density = 0.5 * (isotropic_density + nematic_density)

    isotropic = evaluate_chapter6_spherical_wlc_lever_rule(
        root,
        isotropic_density,
    )
    midpoint = evaluate_chapter6_spherical_wlc_lever_rule(
        root,
        midpoint_density,
    )
    nematic = evaluate_chapter6_spherical_wlc_lever_rule(
        root,
        nematic_density,
    )

    assert isotropic.nematic_volume_fraction == pytest.approx(0.0, abs=1e-14)
    assert midpoint.nematic_volume_fraction == pytest.approx(0.5, abs=1e-14)
    assert nematic.nematic_volume_fraction == pytest.approx(1.0, abs=1e-14)
    assert isotropic.reconstruction_error < 1e-14
    assert midpoint.reconstruction_error < 1e-14
    assert nematic.reconstruction_error < 1e-14
    with pytest.raises(ValueError, match="inside the coexistence interval"):
        evaluate_chapter6_spherical_wlc_lever_rule(
            root,
            isotropic_density - 1e-4,
        )

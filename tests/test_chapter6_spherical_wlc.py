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
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    chapter6_spherical_wlc_geometry,
    evaluate_chapter6_spherical_wlc_propagator,
    evaluate_chapter6_spherical_wlc_population,
    evaluate_chapter6_spherical_wlc_isotropic_state,
    evaluate_chapter6_spherical_wlc_phase_residual,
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
    explicit_modes = (
        molecular_weights @ propagator.segment_harmonic_coefficients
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

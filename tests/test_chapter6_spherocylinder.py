import numpy as np
import pytest

from chromonic.chapter6_spherocylinder import (
    chapter6_spherocylinder_geometry,
    evaluate_chapter6_spherocylinder_phase_residual,
    evaluate_chapter6_spherocylinder_free_energy,
    solve_chapter6_spherocylinder_phase,
)
from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.odf import boltzmann_odf, legendre_p2, uniform_odf


def test_spherocylinder_pair_geometry_recovers_sphere_and_point_limits():
    sphere = chapter6_spherocylinder_geometry(
        lengths=np.array([0.0]),
        rod_diameter=2.0,
        solvent_diameter=2.0,
    )
    expected_sphere_excluded = 4.0 * np.pi * 2.0**3 / 3.0
    assert sphere.rod_pair_orientation_independent[0, 0] == pytest.approx(
        expected_sphere_excluded
    )
    assert sphere.rod_solvent_excluded[0] == pytest.approx(
        expected_sphere_excluded
    )
    assert sphere.solvent_pair_excluded == pytest.approx(
        expected_sphere_excluded
    )

    point = chapter6_spherocylinder_geometry(
        lengths=np.array([3.0]),
        rod_diameter=1.2,
        solvent_diameter=0.0,
    )
    rod_volume = (
        np.pi * 1.2**2 * 3.0 / 4.0
        + np.pi * 1.2**3 / 6.0
    )
    assert point.rod_solvent_excluded[0] == pytest.approx(rod_volume)


def test_spherocylinder_alignment_keeps_endcap_excluded_volume():
    geometry = chapter6_spherocylinder_geometry(
        lengths=np.array([2.0, 5.0]),
        rod_diameter=0.4,
        solvent_diameter=0.2,
    )

    assert np.all(geometry.rod_pair_orientation_independent > 0.0)
    assert geometry.angular_pair_prefactors[0, 1] == pytest.approx(
        2.0 * 0.4 * 2.0 * 5.0
    )


def test_spherocylinder_free_energy_is_sum_of_one_ledger():
    basis = even_legendre_wlc_basis(8, 96)
    odfs = np.vstack(
        [
            uniform_odf(basis.grid),
            boltzmann_odf(
                basis.grid,
                -2.0 * legendre_p2(basis.grid.nodes),
            ),
        ]
    )
    state = evaluate_chapter6_spherocylinder_free_energy(
        basis=basis,
        lengths=np.array([1.0, 3.0]),
        aggregate_densities=np.array([0.2, 0.05]),
        distributions=odfs,
        solvent_density=0.4,
        beta=1.0,
        stacking_energy=0.7,
        rod_diameter=0.2,
        solvent_diameter=0.1,
        maier_saupe_strength=0.3,
    )
    components = (
        state.stacking_free_energy_density
        + state.aggregate_mixing_free_energy_density
        + state.solvent_mixing_free_energy_density
        + state.orientational_free_energy_density
        + state.rod_rod_free_energy_density
        + state.rod_solvent_free_energy_density
        + state.solvent_solvent_free_energy_density
        + state.maier_saupe_free_energy_density
    )

    assert state.free_energy_density == pytest.approx(components)
    assert np.allclose(
        state.pair_angular_averages,
        state.pair_angular_averages.T,
    )


def test_common_field_generates_length_dependent_positive_odfs():
    basis = even_legendre_wlc_basis(8, 96)
    residual = evaluate_chapter6_spherocylinder_phase_residual(
        basis=basis,
        length_indices=np.arange(1, 5, dtype=float),
        molecular_density=0.8,
        field_coefficients=np.array([-0.3, 0.04, -0.006, 0.0]),
        monomer_chemical_potential_effective=-0.5,
        log_aggregate_density=-1.0,
        log_solvent_density=-0.7,
        solvent_reservoir_chemical_potential=-0.2,
        beta=1.0,
        stacking_energy=0.4,
        length_unit=1.0,
        rod_diameter=0.1,
        solvent_diameter=0.2,
        maier_saupe_strength=0.0,
    )
    state = residual.state

    assert np.all(state.distributions > 0.0)
    assert np.allclose(state.distributions @ basis.grid.weights, 1.0)
    assert state.order_parameters[-1] > state.order_parameters[0]


def test_zero_field_phase_residual_has_zero_modal_components():
    basis = even_legendre_wlc_basis(8, 96)
    root = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=np.arange(1, 4, dtype=float),
        molecular_density=0.2,
        initial_field_coefficients=np.zeros(4),
        initial_monomer_chemical_potential_effective=-1.0,
        initial_log_aggregate_density=-2.0,
        initial_log_solvent_density=-1.0,
        solvent_reservoir_chemical_potential=-0.5,
        beta=1.0,
        stacking_energy=0.3,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.2,
        maier_saupe_strength=0.0,
        tolerance=1e-9,
        max_iterations=60,
    )

    assert root.converged
    assert np.max(np.abs(root.result.field_residuals)) < 1e-9
    assert abs(root.result.state.total_order_parameter) < 1e-10

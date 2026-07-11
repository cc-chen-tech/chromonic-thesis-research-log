import numpy as np
import pytest

from chromonic.chapter6_spherocylinder import (
    chapter6_spherocylinder_parent_composition,
    chapter6_spherocylinder_geometry,
    diagnose_chapter6_spherocylinder_tail,
    evaluate_chapter6_spherocylinder_coexistence_point,
    evaluate_chapter6_spherocylinder_phase_residual,
    evaluate_chapter6_spherocylinder_free_energy,
    evaluate_chapter6_spherocylinder_thermodynamics,
    scan_chapter6_spherocylinder_refinement,
    solve_chapter6_spherocylinder_phase,
    solve_chapter6_spherocylinder_coexistence,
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


def test_spherocylinder_free_energy_accepts_zero_odf_support():
    basis = even_legendre_wlc_basis(8, 96)
    distribution = np.zeros_like(basis.grid.nodes)
    distribution[-4:] = 1.0
    state = evaluate_chapter6_spherocylinder_free_energy(
        basis=basis,
        lengths=np.array([2.0]),
        aggregate_densities=np.array([0.2]),
        distributions=distribution[None, :],
        solvent_density=0.1,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.1,
        solvent_diameter=0.1,
    )

    assert np.isfinite(state.orientational_free_energy_density)
    assert np.isfinite(state.free_energy_density)


def test_spherocylinder_thermodynamics_accepts_zero_density_tail():
    basis = even_legendre_wlc_basis(8, 96)
    distributions = np.vstack(
        [uniform_odf(basis.grid), uniform_odf(basis.grid)]
    )
    thermo = evaluate_chapter6_spherocylinder_thermodynamics(
        basis=basis,
        lengths=np.array([1.0, 2.0]),
        aggregate_densities=np.array([0.2, 0.0]),
        distributions=distributions,
        solvent_density=0.1,
        beta=1.0,
        stacking_energy=0.0,
        rod_diameter=0.1,
        solvent_diameter=0.1,
    )

    assert np.isneginf(thermo.aggregate_chemical_potentials[1])
    assert np.isfinite(thermo.osmotic_pressure)
    assert np.isfinite(thermo.virial_osmotic_pressure)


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


def _spherocylinder_thermodynamic_example():
    basis = even_legendre_wlc_basis(8, 96)
    densities = np.array([0.15, 0.08, 0.03])
    distributions = np.vstack(
        [
            boltzmann_odf(
                basis.grid,
                -amplitude * legendre_p2(basis.grid.nodes),
            )
            for amplitude in (0.2, 0.8, 2.0)
        ]
    )
    common = dict(
        basis=basis,
        lengths=np.array([1.0, 2.0, 4.0]),
        distributions=distributions,
        solvent_density=0.25,
        beta=1.0,
        stacking_energy=0.6,
        rod_diameter=0.15,
        solvent_diameter=0.1,
        maier_saupe_strength=0.2,
    )
    thermo = evaluate_chapter6_spherocylinder_thermodynamics(
        aggregate_densities=densities,
        **common,
    )
    return densities, common, thermo


def test_spherocylinder_chemical_potentials_match_density_derivatives():
    densities, common, thermo = _spherocylinder_thermodynamic_example()
    step = 1e-6
    plus = densities.copy()
    minus = densities.copy()
    plus[1] += step
    minus[1] -= step
    plus_f = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=plus,
        **common,
    ).free_energy_density
    minus_f = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=minus,
        **common,
    ).free_energy_density

    assert thermo.aggregate_chemical_potentials[1] == pytest.approx(
        (plus_f - minus_f) / (2.0 * step),
        rel=3e-5,
    )

    solvent_plus = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=densities,
        **{**common, "solvent_density": 0.25 + step},
    ).free_energy_density
    solvent_minus = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=densities,
        **{**common, "solvent_density": 0.25 - step},
    ).free_energy_density
    assert thermo.solvent_chemical_potential == pytest.approx(
        (solvent_plus - solvent_minus) / (2.0 * step),
        rel=3e-5,
    )


def test_spherocylinder_pressure_matches_both_ledger_identities():
    densities, _, thermo = _spherocylinder_thermodynamic_example()
    free = thermo.free_energy
    legendre = (
        np.dot(densities, thermo.aggregate_chemical_potentials)
        + free.solvent_density * thermo.solvent_chemical_potential
        - free.free_energy_density
    )
    virial = (
        free.aggregate_density
        + free.solvent_density
        + free.rod_rod_free_energy_density
        + free.rod_solvent_free_energy_density
        + free.solvent_solvent_free_energy_density
        + free.maier_saupe_free_energy_density
    )

    assert thermo.osmotic_pressure == pytest.approx(legendre)
    assert thermo.osmotic_pressure == pytest.approx(virial)
    assert abs(thermo.virial_identity_error) < 1e-12


def test_phase_multiplier_matches_full_chemical_potential_per_monomer():
    basis = even_legendre_wlc_basis(8, 96)
    indices = np.arange(1, 4, dtype=float)
    root = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=indices,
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
        tolerance=1e-10,
        max_iterations=60,
    )
    state = root.result.state
    thermo = evaluate_chapter6_spherocylinder_thermodynamics(
        basis=basis,
        lengths=state.physical_lengths,
        aggregate_densities=state.aggregate_densities,
        distributions=state.distributions,
        solvent_density=state.solvent_density,
        beta=1.0,
        stacking_energy=0.3,
        rod_diameter=0.05,
        solvent_diameter=0.2,
    )

    assert root.converged
    assert np.allclose(
        thermo.aggregate_chemical_potentials / indices,
        root.result.monomer_chemical_potential,
        atol=2e-9,
    )


def test_spherocylinder_tail_is_effective_multiplier_minus_field_minimum():
    basis = even_legendre_wlc_basis(8, 96)
    root = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=np.arange(1, 9, dtype=float),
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
        tolerance=1e-9,
        max_iterations=60,
    )
    tail = diagnose_chapter6_spherocylinder_tail(root)
    expected = (
        root.result.monomer_chemical_potential_effective
        - np.min(root.result.state.field_values)
    )

    assert root.converged
    assert tail.tail_exponent == pytest.approx(expected)
    assert tail.normalizable is bool(expected < 0.0)


def test_spherocylinder_coexistence_point_eliminates_monomer_chemical_potential():
    basis = even_legendre_wlc_basis(12, 96)
    point = evaluate_chapter6_spherocylinder_coexistence_point(
        basis=basis,
        length_indices=np.arange(1, 5, dtype=float),
        nematic_molecular_density=40.0,
        initial_isotropic_molecular_density=2.0,
        initial_nematic_field_coefficients=np.array(
            [-0.7, -0.05, -0.008, -0.001, 0.0, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=-0.7,
        initial_nematic_log_aggregate_density=np.log(40.0 / 3.5),
        initial_nematic_log_solvent_density=-2.0,
        solvent_reservoir_chemical_potential=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-8,
        phase_max_iterations=60,
    )

    assert point.nematic.converged
    assert abs(point.monomer_chemical_potential_residual) < 1e-9
    assert np.isfinite(point.pressure_residual)


def test_spherocylinder_slender_monodisperse_binodal_matches_onsager():
    basis = even_legendre_wlc_basis(20, 160)
    root = solve_chapter6_spherocylinder_coexistence(
        basis=basis,
        length_indices=np.array([1.0]),
        initial_isotropic_molecular_density=4190.0,
        initial_nematic_molecular_density=5340.0,
        initial_nematic_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=0.0,
        initial_nematic_log_aggregate_density=np.log(5340.0),
        initial_nematic_log_solvent_density=-100.0,
        solvent_reservoir_chemical_potential=-100.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.001,
        solvent_diameter=0.0,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=50,
    )
    concentration_i = 0.001 * root.result.isotropic_molecular_density
    concentration_n = 0.001 * root.result.nematic_molecular_density

    assert root.converged
    assert concentration_i == pytest.approx(4.1884, rel=5e-3)
    assert concentration_n == pytest.approx(5.3361, rel=5e-3)


def test_spherocylinder_parent_composition_obeys_both_lever_rules():
    basis = even_legendre_wlc_basis(20, 160)
    root = solve_chapter6_spherocylinder_coexistence(
        basis=basis,
        length_indices=np.array([1.0]),
        initial_isotropic_molecular_density=4190.0,
        initial_nematic_molecular_density=5340.0,
        initial_nematic_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=0.0,
        initial_nematic_log_aggregate_density=np.log(5340.0),
        initial_nematic_log_solvent_density=-100.0,
        solvent_reservoir_chemical_potential=-100.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.001,
        solvent_diameter=0.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=50,
    )
    parent = chapter6_spherocylinder_parent_composition(root, 0.35)
    isotropic = root.result.isotropic.result.state
    nematic = root.result.nematic.result.state

    assert parent.molecular_density == pytest.approx(
        0.65 * isotropic.molecular_density
        + 0.35 * nematic.molecular_density
    )
    assert parent.solvent_density == pytest.approx(
        0.65 * isotropic.solvent_density
        + 0.35 * nematic.solvent_density
    )


def test_spherocylinder_refinement_preserves_solvent_mode_length_order():
    scan = scan_chapter6_spherocylinder_refinement(
        solvent_reservoir_chemical_potentials=(-4.0, -2.0),
        maximum_degrees=(4, 6),
        length_cutoffs=(2, 3),
        quadrature_points=64,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.0,
        initial_isotropic_molecular_density=40.0,
        initial_nematic_molecular_density=60.0,
        phase_tolerance=1e-7,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
    )

    assert len(scan.points) == 8
    assert [
        point.solvent_reservoir_chemical_potential
        for point in scan.points[:4]
    ] == [-4.0, -4.0, -4.0, -4.0]
    assert all(point.root.converged for point in scan.points)


def test_high_mode_weak_meanfield_branch_ends_before_long_length_binodal():
    scan = scan_chapter6_spherocylinder_refinement(
        solvent_reservoir_chemical_potentials=(-6.0,),
        maximum_degrees=(20,),
        length_cutoffs=(2, 3, 5),
        quadrature_points=160,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.02,
        initial_isotropic_molecular_density=40.0,
        initial_nematic_molecular_density=60.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-6,
    )

    short, intermediate, long = scan.points
    assert short.root.converged
    assert intermediate.root.converged
    assert not long.root.converged
    assert long.root.status == "spherocylinder_coexistence_not_converged"
    assert long.pressure_residual > 0.1
    assert long.phase_residual < 1e-7


def test_maier_saupe_field_enters_only_p2_mode():
    basis = even_legendre_wlc_basis(8, 96)
    common = dict(
        basis=basis,
        length_indices=np.arange(1, 5, dtype=float),
        molecular_density=20.0,
        field_coefficients=np.array([-0.5, -0.04, -0.006, 0.0]),
        monomer_chemical_potential_effective=-0.5,
        log_aggregate_density=np.log(7.0),
        log_solvent_density=-2.0,
        solvent_reservoir_chemical_potential=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
    )
    without = evaluate_chapter6_spherocylinder_phase_residual(
        maier_saupe_strength=0.0,
        **common,
    )
    with_strength = evaluate_chapter6_spherocylinder_phase_residual(
        maier_saupe_strength=0.2,
        **common,
    )

    assert np.allclose(
        with_strength.state.meanfield_target_coefficients[1:],
        0.0,
        atol=1e-14,
    )
    assert with_strength.state.meanfield_target_coefficients[0] < 0.0
    assert np.allclose(
        with_strength.state.excluded_target_coefficients,
        without.state.excluded_target_coefficients,
    )

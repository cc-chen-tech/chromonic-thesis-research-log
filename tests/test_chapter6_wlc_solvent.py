import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_wlc_solvent import (
    chapter6_wlc_solvent_parent_composition,
    diagnose_chapter6_wlc_solvent_tail,
    evaluate_chapter6_wlc_solvent_coexistence_point,
    evaluate_chapter6_wlc_solvent_phase_residual,
    evaluate_chapter6_wlc_solvent_free_energy,
    evaluate_chapter6_wlc_solvent_thermodynamics,
    solve_chapter6_wlc_solvent_coexistence,
    scan_chapter6_wlc_solvent_refinement,
    solve_chapter6_wlc_solvent_phase,
)
from chromonic.odf import boltzmann_odf


def test_wlc_solvent_phase_builds_normalized_segment_states_and_residuals():
    basis = even_legendre_wlc_basis(8, 96)
    residual = evaluate_chapter6_wlc_solvent_phase_residual(
        basis=basis,
        length_indices=np.arange(1, 5, dtype=float),
        molecular_density=1.2,
        field_coefficients=np.array([-0.3, -0.02, -0.004, 0.0]),
        monomer_chemical_potential_effective=-1.2,
        log_aggregate_density=-0.4,
        log_solvent_density=-2.0,
        solvent_reservoir_chemical_potential=-2.0,
        beta=1.0,
        stacking_energy=0.4,
        length_unit=1.0,
        rod_diameter=0.1,
        solvent_diameter=0.2,
        persistence_length=10.0,
        maier_saupe_strength=0.2,
    )
    state = residual.state

    assert np.all(np.isfinite(state.propagator.log_partition_factors))
    assert state.propagator.segment_odf_coefficients.shape == (4, 5)
    assert np.allclose(
        state.propagator.segment_odf_coefficients[:, 0],
        1.0,
        atol=2e-12,
    )
    assert residual.field_residuals.shape == (4,)
    assert residual.residual_vector.shape == (7,)
    assert np.isfinite(residual.solvent_chemical_potential)
    assert np.isfinite(residual.monomer_chemical_potential)


def test_zero_field_wlc_solvent_phase_closes_isotropic_state():
    basis = even_legendre_wlc_basis(8, 96)
    root = solve_chapter6_wlc_solvent_phase(
        basis=basis,
        length_indices=np.arange(1, 7, dtype=float),
        molecular_density=0.5,
        initial_field_coefficients=np.zeros(4),
        initial_monomer_chemical_potential_effective=-1.2,
        initial_log_aggregate_density=-1.0,
        initial_log_solvent_density=-2.0,
        solvent_reservoir_chemical_potential=-2.0,
        beta=1.0,
        stacking_energy=0.4,
        length_unit=1.0,
        rod_diameter=0.1,
        solvent_diameter=0.2,
        persistence_length=10.0,
        maier_saupe_strength=0.0,
        tolerance=1e-10,
        max_iterations=60,
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-9
    assert np.max(np.abs(root.result.field_residuals)) < 1e-11
    assert abs(root.result.state.total_order_parameter) < 1e-11
    assert root.result.state.solvent_density > 0.0
    assert root.result.state.mean_length > 1.0


def test_wlc_segment_modes_approach_rigid_length_boltzmann_odfs():
    basis = even_legendre_wlc_basis(12, 128)
    lengths = np.arange(1, 5, dtype=float)
    field = np.array([-0.25, -0.03, -0.006, -0.001, 0.0, 0.0])
    residual = evaluate_chapter6_wlc_solvent_phase_residual(
        basis=basis,
        length_indices=lengths,
        molecular_density=1.0,
        field_coefficients=field,
        monomer_chemical_potential_effective=-1.2,
        log_aggregate_density=-0.6,
        log_solvent_density=-2.0,
        solvent_reservoir_chemical_potential=-2.0,
        beta=1.0,
        stacking_energy=0.2,
        length_unit=1.0,
        rod_diameter=0.1,
        solvent_diameter=0.2,
        persistence_length=1e8,
        maier_saupe_strength=0.0,
    )
    field_values = field @ basis.basis_values[1:]
    expected = []
    for length in lengths:
        distribution = boltzmann_odf(basis.grid, length * field_values)
        expected.append(
            (distribution * basis.grid.weights) @ basis.basis_values.T
        )

    assert np.allclose(
        residual.state.propagator.segment_odf_coefficients[:, :4],
        np.array(expected)[:, :4],
        rtol=1e-4,
        atol=2e-7,
    )


def test_ordered_explicit_solvent_wlc_phase_has_normalizable_tail():
    basis = even_legendre_wlc_basis(12, 128)
    root = solve_chapter6_wlc_solvent_phase(
        basis=basis,
        length_indices=np.arange(1, 21, dtype=float),
        molecular_density=40.0,
        initial_field_coefficients=np.array(
            [-1.0, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_monomer_chemical_potential_effective=-1.0,
        initial_log_aggregate_density=np.log(40.0 / 3.0),
        initial_log_solvent_density=-4.0,
        solvent_reservoir_chemical_potential=-4.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        persistence_length=10.0,
        maier_saupe_strength=0.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    tail_exponent = (
        root.result.monomer_chemical_potential_effective
        + root.result.state.propagator.dominant_eigenvalue
    )

    assert root.converged
    assert root.result.state.total_order_parameter > 0.7
    assert root.result.state.mean_length > 5.0
    assert tail_exponent < 0.0
    assert root.result.state.solvent_density > 0.0


def _ordered_root():
    basis = even_legendre_wlc_basis(12, 128)
    return solve_chapter6_wlc_solvent_phase(
        basis=basis,
        length_indices=np.arange(1, 21, dtype=float),
        molecular_density=40.0,
        initial_field_coefficients=np.array(
            [-1.0, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_monomer_chemical_potential_effective=-1.0,
        initial_log_aggregate_density=np.log(40.0 / 3.0),
        initial_log_solvent_density=-4.0,
        solvent_reservoir_chemical_potential=-4.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        persistence_length=10.0,
        maier_saupe_strength=0.0,
        tolerance=1e-10,
        max_iterations=60,
    )


def test_wlc_solvent_free_energy_is_one_on_shell_helmholtz_ledger():
    root = _ordered_root()
    free = evaluate_chapter6_wlc_solvent_free_energy(
        root.result,
        beta=1.0,
        stacking_energy=0.0,
        maier_saupe_strength=0.0,
    )
    components = (
        free.aggregate_ideal_stacking_free_energy_density
        + free.solvent_mixing_free_energy_density
        + free.single_chain_free_energy_density
        + free.isotropic_angular_excluded_free_energy_density
        - free.anisotropic_angular_excluded_free_energy_density
        - free.maier_saupe_free_energy_density
        + free.orientation_independent_rod_pair_free_energy_density
        + free.rod_solvent_free_energy_density
        + free.solvent_solvent_free_energy_density
    )

    assert root.converged
    assert free.free_energy_density == pytest.approx(components, rel=2e-13)
    assert free.isotropic_angular_excluded_free_energy_density > 0.0
    assert free.anisotropic_angular_excluded_free_energy_density < 0.0


def test_wlc_solvent_chemical_potentials_and_pressure_share_the_ledger():
    root = _ordered_root()
    thermo = evaluate_chapter6_wlc_solvent_thermodynamics(
        root.result,
        beta=1.0,
        stacking_energy=0.0,
        maier_saupe_strength=0.0,
    )
    indices = root.result.state.length_indices

    assert np.allclose(
        thermo.aggregate_chemical_potentials / indices,
        root.result.monomer_chemical_potential,
        rtol=2e-9,
        atol=2e-9,
    )
    assert thermo.solvent_chemical_potential == pytest.approx(
        root.result.solvent_chemical_potential,
        rel=2e-10,
    )
    assert thermo.osmotic_pressure == pytest.approx(
        thermo.virial_osmotic_pressure,
        rel=2e-10,
    )
    assert abs(thermo.virial_identity_error) < 1e-9


def test_wlc_solvent_free_energy_solvent_derivative_matches_mu_s():
    root = _ordered_root()
    state = root.result.state
    step = 1e-6
    plus = evaluate_chapter6_wlc_solvent_free_energy(
        root.result,
        beta=1.0,
        stacking_energy=0.0,
        maier_saupe_strength=0.0,
        solvent_density=state.solvent_density + step,
    )
    minus = evaluate_chapter6_wlc_solvent_free_energy(
        root.result,
        beta=1.0,
        stacking_energy=0.0,
        maier_saupe_strength=0.0,
        solvent_density=state.solvent_density - step,
    )
    numerical = (plus.free_energy_density - minus.free_energy_density) / (
        2.0 * step
    )

    assert numerical == pytest.approx(
        root.result.solvent_chemical_potential,
        rel=2e-7,
    )


def test_wlc_solvent_tail_uses_dominant_generator_slope():
    root = _ordered_root()
    tail = diagnose_chapter6_wlc_solvent_tail(root)
    log_partitions = root.result.state.propagator.log_partition_factors
    terminal_partition_slope = log_partitions[-1] - log_partitions[-2]

    assert tail.normalizable
    assert tail.tail_exponent < 0.0
    assert tail.tail_exponent == pytest.approx(
        root.result.monomer_chemical_potential_effective
        + root.result.state.propagator.dominant_eigenvalue,
        abs=2e-13,
    )
    assert terminal_partition_slope == pytest.approx(
        tail.dominant_eigenvalue,
        abs=2e-4,
    )


def test_reminimized_semigrand_density_derivative_is_monomer_mu():
    root = _ordered_root()
    state = root.result.state
    step = 2e-3
    semigrand = []
    for density in (40.0 - step, 40.0 + step):
        shifted = solve_chapter6_wlc_solvent_phase(
            basis=state.basis,
            length_indices=state.length_indices,
            molecular_density=density,
            initial_field_coefficients=state.field_coefficients,
            initial_monomer_chemical_potential_effective=(
                root.result.monomer_chemical_potential_effective
            ),
            initial_log_aggregate_density=np.log(state.aggregate_density),
            initial_log_solvent_density=np.log(state.solvent_density),
            solvent_reservoir_chemical_potential=-4.0,
            beta=1.0,
            stacking_energy=0.0,
            length_unit=1.0,
            rod_diameter=0.05,
            solvent_diameter=0.1,
            persistence_length=10.0,
            maier_saupe_strength=0.0,
            tolerance=1e-10,
            max_iterations=60,
        )
        free = evaluate_chapter6_wlc_solvent_free_energy(
            shifted.result,
            beta=1.0,
            stacking_energy=0.0,
            maier_saupe_strength=0.0,
        )
        assert shifted.converged
        semigrand.append(
            free.free_energy_density + 4.0 * shifted.result.state.solvent_density
        )
    numerical = (semigrand[1] - semigrand[0]) / (2.0 * step)

    assert numerical == pytest.approx(
        root.result.monomer_chemical_potential,
        rel=2e-6,
        abs=2e-6,
    )


def test_wlc_solvent_coexistence_point_eliminates_monomer_and_solvent_mu():
    basis = even_legendre_wlc_basis(12, 128)
    point = evaluate_chapter6_wlc_solvent_coexistence_point(
        basis=basis,
        length_indices=np.arange(1, 21, dtype=float),
        nematic_molecular_density=40.0,
        initial_isotropic_molecular_density=20.0,
        initial_nematic_field_coefficients=np.array(
            [-1.0, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=-1.0,
        initial_nematic_log_aggregate_density=np.log(40.0 / 3.0),
        initial_nematic_log_solvent_density=-4.0,
        solvent_reservoir_chemical_potential=-4.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        persistence_length=10.0,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-9,
        phase_max_iterations=60,
    )

    assert point.isotropic.converged and point.nematic.converged
    assert abs(point.monomer_chemical_potential_residual) < 1e-9
    assert abs(point.solvent_chemical_potential_residual) < 1e-9
    assert np.isfinite(point.pressure_residual)
    assert point.nematic.result.state.total_order_parameter > 0.7
    assert point.isotropic_tail.normalizable
    assert point.nematic_tail.normalizable


def test_wlc_solvent_coexistence_closes_normalizable_fractionating_root():
    basis = even_legendre_wlc_basis(12, 128)
    root = solve_chapter6_wlc_solvent_coexistence(
        basis=basis,
        length_indices=np.arange(1, 21, dtype=float),
        initial_isotropic_molecular_density=20.0,
        initial_nematic_molecular_density=40.0,
        initial_nematic_field_coefficients=np.array(
            [-1.0, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=-1.0,
        initial_nematic_log_aggregate_density=np.log(40.0 / 3.0),
        initial_nematic_log_solvent_density=-4.0,
        solvent_reservoir_chemical_potential=-4.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        persistence_length=10.0,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
    )
    result = root.result

    assert root.converged
    assert result.isotropic_molecular_density < result.nematic_molecular_density
    assert abs(result.monomer_chemical_potential_residual) < 1e-8
    assert abs(result.solvent_chemical_potential_residual) < 1e-8
    assert abs(result.pressure_residual) < 2e-5
    assert result.isotropic_tail.normalizable
    assert result.nematic_tail.normalizable
    assert (
        result.nematic.result.state.mean_length
        > result.isotropic.result.state.mean_length
    )
    assert result.nematic.result.state.total_order_parameter > 0.4


def test_wlc_solvent_parent_composition_obeys_molecular_and_solvent_levers():
    basis = even_legendre_wlc_basis(12, 128)
    root = solve_chapter6_wlc_solvent_coexistence(
        basis=basis,
        length_indices=np.arange(1, 21, dtype=float),
        initial_isotropic_molecular_density=20.0,
        initial_nematic_molecular_density=40.0,
        initial_nematic_field_coefficients=np.array(
            [-1.0, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=-1.0,
        initial_nematic_log_aggregate_density=np.log(40.0 / 3.0),
        initial_nematic_log_solvent_density=-4.0,
        solvent_reservoir_chemical_potential=-4.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
    )
    parent = chapter6_wlc_solvent_parent_composition(root, 0.35)
    result = root.result

    assert parent.nematic_fraction == pytest.approx(0.35)
    assert parent.parent_molecular_density == pytest.approx(
        0.65 * result.isotropic_molecular_density
        + 0.35 * result.nematic_molecular_density
    )
    assert parent.parent_solvent_density == pytest.approx(
        0.65 * result.isotropic.result.state.solvent_density
        + 0.35 * result.nematic.result.state.solvent_density
    )


def test_wlc_solvent_refinement_preserves_requested_axes_and_separate_verdicts():
    scan = scan_chapter6_wlc_solvent_refinement(
        solvent_reservoir_chemical_potentials=(-4.0, -3.0),
        persistence_lengths=(10.0,),
        maximum_degrees=(12,),
        length_cutoffs=(20,),
        quadrature_points=96,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.0,
        initial_isotropic_molecular_density=20.0,
        initial_nematic_molecular_density=40.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=3e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
    )
    axes = [
        (
            point.solvent_reservoir_chemical_potential,
            point.persistence_length,
            point.maximum_degree,
            point.length_cutoff,
        )
        for point in scan.points
    ]

    assert axes == [
        (-4.0, 10.0, 12, 20),
        (-3.0, 10.0, 12, 20),
    ]
    assert scan.finite_roots_converged
    assert scan.tails_normalizable == all(
        point.isotropic_tail_exponent < 0.0
        and point.nematic_tail_exponent < 0.0
        for point in scan.points
    )
    assert scan.length_cutoff_converged is False
    assert scan.modal_cutoff_converged is False
    assert all(point.phase_residual < 1e-7 for point in scan.points)
    assert scan.status in {
        "wlc_solvent_binodal_converged",
        "wlc_solvent_tail_non_normalizable",
        "wlc_solvent_length_cutoff_not_converged",
        "wlc_solvent_modal_cutoff_not_converged",
    }

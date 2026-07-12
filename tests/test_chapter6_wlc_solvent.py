import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_wlc_solvent import (
    evaluate_chapter6_wlc_solvent_phase_residual,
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

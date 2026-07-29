import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_arb_full_sphere_response import (
    certify_chapter5_wlc_arb_response_block_curvature,
    evaluate_chapter5_wlc_arb_full_sphere_response_block,
    evaluate_chapter5_wlc_arb_full_sphere_finite_atlas,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
    evaluate_chapter6_spherical_wlc_phase_residual,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is an optional rigorous dependency",
)


def _l4_full_sphere_source():
    maximum_degree = 4
    axial_basis = even_legendre_wlc_basis(maximum_degree, 20)
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=axial_basis,
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.37,
        initial_field_coefficients=np.array([-1.2, 0.1]),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=60,
        density_step=0.02,
        maier_saupe_strength=0.0,
    )
    phase = root.result.nematic.result
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(maximum_degree, sphere)
    field = np.zeros(len(basis.mode_degrees) - 1)
    field[basis.axisymmetric_indices[1:] - 1] = (
        phase.state.field_coefficients
    )
    residual = evaluate_chapter6_spherical_wlc_phase_residual(
        basis=basis,
        molecular_density=root.result.nematic_molecular_density,
        field_coefficients=field,
        lambda_effective=phase.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 1.0),
        persistence_length=10.0,
        maier_saupe_strength=0.0,
    )
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(
        evaluate_chapter6_spherical_wlc_axisymmetric_stability(
            residual,
            perturbation_size=2e-4,
        )
    )
    return root, residual, generalized


def test_arb_signed_order_block_reconstructs_the_weighted_fixed_mass_response():
    root, residual, generalized = _l4_full_sphere_source()
    state = residual.state
    density = float(state.target_molecular_density)
    weights = -2.0 * density * state.basis.onsager_eigenvalues[1:]
    spectral_gap = float(
        state.lambda_effective - state.propagator.dominant_eigenvalue
    )

    block = evaluate_chapter5_wlc_arb_full_sphere_response_block(
        generator=state.propagator.generator,
        gaunt_tensors=state.basis.gaunt_tensors,
        mode_orders=state.basis.mode_orders,
        interaction_weights=weights,
        signed_order=-1,
        lambda_effective=state.lambda_effective,
        activity_prefactor=state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=0.99 * spectral_gap,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
    )

    susceptibility = np.asarray(
        generalized.susceptibility_metric,
        dtype=float,
    )
    square_roots = np.sqrt(weights)
    weighted_response = (
        square_roots[:, None] * susceptibility * square_roots[None, :]
    )
    expected = weighted_response[
        np.ix_(block.field_indices, block.field_indices)
    ]

    assert root.converged
    assert block.closed
    assert block.signed_order == -1
    assert block.restricted_basis_dimension == 5
    assert block.field_indices.tolist() == [1, 8]
    assert block.direction_count == 3
    assert block.infinite_length_sum_certified
    assert block.signed_order_selection_validated
    assert block.generator_cross_order_defect < block.selection_tolerance
    assert (
        block.first_insertion_selection_defect
        < block.selection_tolerance
    )
    assert block.maximum_interval_radius < 1e-8
    assert np.max(np.abs(block.midpoint_matrix - expected)) < 1e-6

    generator_errors = np.zeros_like(state.propagator.generator)
    same_order = (
        state.basis.mode_orders[:, None]
        == state.basis.mode_orders[None, :]
    )
    generator_errors[same_order] = 1e-8
    interval_block = evaluate_chapter5_wlc_arb_full_sphere_response_block(
        generator=state.propagator.generator,
        generator_absolute_error_bounds=generator_errors,
        gaunt_tensors=state.basis.gaunt_tensors,
        mode_orders=state.basis.mode_orders,
        interaction_weights=weights,
        signed_order=-1,
        lambda_effective=state.lambda_effective,
        activity_prefactor=state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=0.98 * spectral_gap,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
    )
    assert interval_block.closed
    assert interval_block.maximum_generator_absolute_error == pytest.approx(
        1e-8
    )
    assert (
        interval_block.maximum_interval_radius
        > block.maximum_interval_radius
    )

    degrees = state.basis.mode_degrees[1:]
    orders = state.basis.mode_orders[1:]
    field = state.field_coefficients
    tangent = []
    for index in block.field_indices:
        degree = int(degrees[index])
        axial = np.flatnonzero((degrees == degree) & (orders == 0))
        assert len(axial) == 1
        tangent.append(
            np.sqrt(0.5 * degree * (degree + 1.0))
            * field[axial[0]]
            / np.sqrt(weights[index])
        )
    curvature = certify_chapter5_wlc_arb_response_block_curvature(
        block,
        trial_lower_ratio=0.9,
        goldstone_energy_coordinates=np.asarray(tangent),
        precision_bits=128,
    )

    assert curvature.closed
    assert curvature.goldstone_sector
    assert curvature.fixed_mass_response_psd
    assert curvature.trace_rayleigh_remainder_upper < 0.1
    assert curvature.rotation_reduced_curvature_lower_bound == pytest.approx(
        0.9
    )

    axial_block = evaluate_chapter5_wlc_arb_full_sphere_response_block(
        generator=state.propagator.generator,
        gaunt_tensors=state.basis.gaunt_tensors,
        mode_orders=state.basis.mode_orders,
        interaction_weights=weights,
        signed_order=0,
        lambda_effective=state.lambda_effective,
        activity_prefactor=state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=0.99 * spectral_gap,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
    )
    axial_curvature = certify_chapter5_wlc_arb_response_block_curvature(
        axial_block,
        trial_lower_ratio=0.38,
        precision_bits=128,
    )

    assert axial_curvature.closed
    assert not axial_curvature.goldstone_sector
    assert axial_curvature.shifted_ldlt_positive
    assert axial_curvature.minimum_pivot_lower_bound > 0.0

    atlas = evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
        generator=state.propagator.generator,
        gaunt_tensors=state.basis.gaunt_tensors,
        mode_degrees=state.basis.mode_degrees,
        mode_orders=state.basis.mode_orders,
        field_coefficients=state.field_coefficients,
        interaction_weights=weights,
        lambda_effective=state.lambda_effective,
        activity_prefactor=state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=0.99 * spectral_gap,
        trial_lower_ratio=0.35,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
    )

    assert atlas.closed
    assert atlas.maximum_degree == 4
    assert atlas.signed_order_count == 9
    assert atlas.total_direction_count == 19
    assert atlas.finite_center_rotation_reduced_atlas_certified
    assert not atlas.exact_stationary_source_transferred
    assert not atlas.continuum_coercivity


def test_arb_signed_order_block_rejects_a_nonaxisymmetric_source_generator():
    generator = np.diag([0.0, -0.2, -0.3])
    generator[0, 2] = generator[2, 0] = 1e-3
    gaunts = np.zeros((3, 3, 3))
    gaunts[0] = np.eye(3)
    gaunts[2, 0, 2] = gaunts[2, 2, 0] = 1.0

    with pytest.raises(ValueError, match="selection defects"):
        evaluate_chapter5_wlc_arb_full_sphere_response_block(
            generator=generator,
            gaunt_tensors=gaunts,
            mode_orders=np.array([0, 0, 1]),
            interaction_weights=np.array([0.4, 0.2]),
            signed_order=1,
            lambda_effective=1.0,
            activity_prefactor=0.5,
            target_molecular_density=1.0,
            spectral_gap_lower=0.1,
            length_cutoff=1,
            precision_bits=128,
            exact_infinite_length=True,
        )


def test_arb_signed_order_block_rejects_cross_order_generator_uncertainty():
    generator = np.diag([0.0, -0.2, -0.3])
    gaunts = np.zeros((3, 3, 3))
    gaunts[0] = np.eye(3)
    gaunts[2, 0, 2] = gaunts[2, 2, 0] = 1.0
    errors = np.zeros_like(generator)
    errors[0, 2] = errors[2, 0] = 1e-4

    with pytest.raises(ValueError, match="cross signed order"):
        evaluate_chapter5_wlc_arb_full_sphere_response_block(
            generator=generator,
            generator_absolute_error_bounds=errors,
            gaunt_tensors=gaunts,
            mode_orders=np.array([0, 0, 1]),
            interaction_weights=np.array([0.4, 0.2]),
            signed_order=1,
            lambda_effective=1.0,
            activity_prefactor=0.5,
            target_molecular_density=1.0,
            spectral_gap_lower=0.1,
            length_cutoff=1,
            precision_bits=128,
            exact_infinite_length=True,
        )

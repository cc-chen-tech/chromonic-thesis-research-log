from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    classify_chapter6_spherical_wlc_competing_roots,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
)


@pytest.fixture(scope="module")
def degree_four_stability():
    basis = chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )
    competition = classify_chapter6_spherical_wlc_competing_roots(
        basis=basis,
        molecular_density=2.26104370,
        beta=1.0,
        stacking_energy=0.3,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 0.7),
        persistence_length=10.0,
        maier_saupe_strength=0.4,
        seed_concentration=6.0,
        phase_tolerance=1e-8,
        phase_max_iterations=100,
        perturbation_size=2e-4,
        curvature_tolerance=2e-4,
    )
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        candidates.append(
            (
                float(np.linalg.norm(state.field_coefficients[orders != 0])),
                index,
            )
        )
    aligned_index = min(candidates)[1]
    return evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        competition.roots[aligned_index].result,
        perturbation_size=2e-4,
    )


def test_generalized_stability_whitens_positive_susceptibility(
    degree_four_stability,
):
    result = evaluate_chapter6_spherical_wlc_generalized_stability(
        degree_four_stability,
    )

    assert np.min(result.susceptibility_eigenvalues) > 0.0
    assert result.susceptibility_symmetry_error < 1e-6
    assert result.susceptibility_reconstruction_error < 2e-12
    assert result.generalized_reconstruction_error < 2e-10
    assert result.generalized_goldstone_subspace_overlap > 1.0 - 5e-7
    assert np.max(np.abs(result.generalized_goldstone_curvatures)) < 5e-5
    assert np.max(result.generalized_goldstone_residuals) < 5e-5
    assert result.minimum_physical_curvature > 1.0
    assert result.locally_stable
    assert result.status == "spherical_wlc_generalized_stability_closed"
    assert not result.susceptibility_metric.flags.writeable
    assert not result.whitened_hessian.flags.writeable
    assert not result.physical_generalized_eigenvalues.flags.writeable


def test_generalized_stability_rejects_invalid_inputs(degree_four_stability):
    with pytest.raises(TypeError, match="stability"):
        evaluate_chapter6_spherical_wlc_generalized_stability(object())
    with pytest.raises(ValueError, match="tolerances"):
        evaluate_chapter6_spherical_wlc_generalized_stability(
            degree_four_stability,
            susceptibility_tolerance=0.0,
        )


def test_generalized_stability_rejects_nonpositive_susceptibility(
    degree_four_stability,
):
    certificate = degree_four_stability.reduced_hessian
    fake_certificate = replace(
        certificate,
        segment_response=np.eye(len(certificate.segment_response)),
    )
    fake_stability = replace(
        degree_four_stability,
        reduced_hessian=fake_certificate,
    )

    with pytest.raises(ValueError, match="positive definite"):
        evaluate_chapter6_spherical_wlc_generalized_stability(fake_stability)


def test_generalized_stability_preserves_negative_physical_mode(
    degree_four_stability,
):
    certificate = degree_four_stability.reduced_hessian
    dimension = len(certificate.segment_response)
    tangents = np.asarray(degree_four_stability.goldstone_tangents)
    tangent_projector = tangents.T @ tangents
    physical_projector = np.eye(dimension) - tangent_projector
    physical_basis = np.linalg.qr(tangents.T, mode="complete")[0][:, 2:]
    negative_direction = physical_basis[:, 0]
    hessian = (
        physical_projector
        - 1.25 * np.outer(negative_direction, negative_direction)
    )
    fake_certificate = replace(
        certificate,
        segment_response=-np.eye(dimension),
        reduced_hessian=hessian,
        eigenvalues=np.linalg.eigvalsh(hessian),
    )
    fake_stability = replace(
        degree_four_stability,
        reduced_hessian=fake_certificate,
    )

    result = evaluate_chapter6_spherical_wlc_generalized_stability(
        fake_stability,
        curvature_tolerance=0.0,
    )

    assert result.minimum_physical_curvature == pytest.approx(-0.25)
    assert not result.locally_stable
    assert result.status == "spherical_wlc_generalized_stability_not_closed"

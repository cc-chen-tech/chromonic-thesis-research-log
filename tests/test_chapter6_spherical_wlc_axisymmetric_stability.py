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
    evaluate_chapter6_spherical_wlc_reduced_hessian,
)


@pytest.fixture(scope="module")
def degree_four_competition():
    basis = chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )
    return classify_chapter6_spherical_wlc_competing_roots(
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


def _aligned_ordered_index(competition):
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        nonaxisymmetric_norm = np.linalg.norm(
            state.field_coefficients[orders != 0]
        )
        candidates.append((nonaxisymmetric_norm, index))
    return min(candidates)[1]


def test_reduced_hessian_certificate_matches_existing_competition(
    degree_four_competition,
):
    competition = degree_four_competition
    index = _aligned_ordered_index(competition)
    certificate = evaluate_chapter6_spherical_wlc_reduced_hessian(
        competition.roots[index].result,
        perturbation_size=2e-4,
    )

    assert np.allclose(
        certificate.reduced_hessian,
        competition.reduced_hessians[index],
        rtol=0.0,
        atol=2e-10,
    )
    assert np.allclose(
        certificate.eigenvalues,
        competition.reduced_hessian_eigenvalues[index],
        rtol=0.0,
        atol=2e-10,
    )
    assert certificate.symmetry_error == pytest.approx(
        competition.reduced_hessian_symmetry_errors[index],
        abs=2e-12,
    )
    assert certificate.status == "spherical_wlc_reduced_hessian_closed"


def test_reduced_hessian_certificate_rejects_nonstationary_source(
    degree_four_competition,
):
    index = _aligned_ordered_index(degree_four_competition)
    source = degree_four_competition.roots[index].result

    with pytest.raises(ValueError, match="stationary"):
        evaluate_chapter6_spherical_wlc_reduced_hessian(
            replace(source, max_abs_residual=1e-3),
        )

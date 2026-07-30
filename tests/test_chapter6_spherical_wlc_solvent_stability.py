from dataclasses import replace

import numpy as np
import pytest

from chromonic import chapter6_spherical_wlc_solvent as spherical_wlc_solvent
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis
from chromonic.chapter6_spherical_wlc_solvent import (
    chapter6_spherical_wlc_solvent_geometry,
    classify_chapter6_spherical_wlc_solvent_roots,
    evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_solvent_reduced_hessian,
    evaluate_chapter6_spherical_wlc_solvent_reduced_state,
)


@pytest.fixture(scope="module")
def degree_four_solvent_competition():
    basis = chapter6_real_apolar_wlc_basis(
        4,
        chapter6_full_sphere_quadrature(20, 48),
    )
    return classify_chapter6_spherical_wlc_solvent_roots(
        basis=basis,
        molecular_density=28.0,
        beta=1.0,
        stacking_energy=0.0,
        geometry=chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1),
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=-4.0,
        seed_concentration=6.0,
        phase_tolerance=2e-8,
        perturbation_size=2e-4,
    )


def _aligned_ordered_index(competition):
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    candidates = []
    for index in competition.stationary_indices:
        state = competition.roots[index].result.state
        if state.second_rank_order_norm <= 0.2:
            continue
        candidates.append(
            (
                np.linalg.norm(state.field_coefficients[orders != 0]),
                index,
            )
        )
    return min(candidates)[1]


def test_solvent_reduced_hessian_certificate_matches_existing_competition(
    degree_four_solvent_competition,
):
    competition = degree_four_solvent_competition
    index = competition.preferred_index
    certificate = evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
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
    assert certificate.status == "spherical_wlc_solvent_reduced_hessian_closed"
    assert not certificate.reduced_hessian.flags.writeable
    assert not certificate.eigenvalues.flags.writeable


def test_solvent_reduced_hessian_rejects_nonstationary_source(
    degree_four_solvent_competition,
):
    source = degree_four_solvent_competition.preferred_root.result

    with pytest.raises(ValueError, match="stationary"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
            replace(source, max_abs_residual=1e-3),
        )


def test_solvent_reduced_hessian_rejects_invalid_source_thermodynamics(
    degree_four_solvent_competition,
):
    source = degree_four_solvent_competition.preferred_root.result
    pressure_bad = replace(
        source,
        state=replace(source.state, pressure_identity_error=1e-3),
    )
    population_bad = replace(source.state.population, tail_exponent=0.0)
    tail_bad = replace(
        source,
        state=replace(
            source.state,
            base_state=replace(
                source.state.base_state,
                population=population_bad,
            ),
        ),
    )

    with pytest.raises(ValueError, match="pressure identity"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(pressure_bad)
    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(tail_bad)
    with pytest.raises(ValueError, match="perturbation_size"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
            source,
            perturbation_size=0.0,
        )


def test_solvent_reduced_hessian_matches_semigrand_directional_curvature(
    degree_four_solvent_competition,
):
    source = degree_four_solvent_competition.preferred_root.result
    state = source.state
    certificate = evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
        source,
        perturbation_size=2e-4,
    )
    direction = np.arange(1, len(state.field_coefficients) + 1, dtype=float)
    direction /= np.linalg.norm(direction)
    step = 2e-4
    arguments = dict(
        basis=state.basis,
        molecular_density=state.target_molecular_density,
        beta=state.base_state.beta,
        stacking_energy=state.base_state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        solvent_reservoir_chemical_potential=(
            state.solvent_reservoir_chemical_potential
        ),
        maier_saupe_strength=state.base_state.maier_saupe_strength,
    )
    plus = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        field_coefficients=state.field_coefficients + step * direction,
        **arguments,
    ).result.state.semi_grand_free_energy_density
    minus = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        field_coefficients=state.field_coefficients - step * direction,
        **arguments,
    ).result.state.semi_grand_free_energy_density
    direct = (
        plus - 2.0 * state.semi_grand_free_energy_density + minus
    ) / step**2
    response = float(
        direction @ certificate.reduced_hessian @ direction
    )

    assert direct == pytest.approx(response, rel=3e-3, abs=3e-3)


def test_solvent_axisymmetric_stability_resolves_goldstone_and_physical_modes(
    degree_four_solvent_competition,
):
    index = _aligned_ordered_index(degree_four_solvent_competition)
    result = evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(
        degree_four_solvent_competition.roots[index].result,
        perturbation_size=2e-4,
    )

    assert result.signed_orders == tuple(range(-4, 5))
    assert result.cross_block_max_abs < 5e-4
    assert result.paired_block_spectrum_error < 5e-4
    assert result.block_union_spectrum_error < 5e-4
    assert np.max(np.abs(result.goldstone_curvatures)) < 5e-4
    assert np.max(result.goldstone_residuals) < 5e-4
    assert result.goldstone_subspace_overlap > 1.0 - 5e-4
    assert result.goldstone_tangents.shape == (2, 14)
    assert np.allclose(
        result.goldstone_tangents @ result.goldstone_tangents.T,
        np.eye(2),
        atol=2e-14,
    )
    assert result.minimum_nongoldstone_curvature > 0.0
    assert result.locally_stable
    assert result.status == "spherical_wlc_solvent_axisymmetric_stability_closed"
    assert not result.goldstone_tangents.flags.writeable
    assert not result.goldstone_residuals.flags.writeable


def test_solvent_axisymmetric_stability_is_centered_step_stable(
    degree_four_solvent_competition,
):
    index = _aligned_ordered_index(degree_four_solvent_competition)
    source = degree_four_solvent_competition.roots[index].result
    coarse = evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
    )
    fine = evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(
        source,
        perturbation_size=1e-4,
    )

    assert abs(
        coarse.minimum_nongoldstone_curvature
        - fine.minimum_nongoldstone_curvature
    ) < 5e-4
    assert np.max(
        np.abs(coarse.block_minimum_curvatures - fine.block_minimum_curvatures)
    ) < 5e-4


def test_solvent_axisymmetric_stability_does_not_discard_soft_physical_modes(
    degree_four_solvent_competition,
    monkeypatch,
):
    index = _aligned_ordered_index(degree_four_solvent_competition)
    source = degree_four_solvent_competition.roots[index].result
    certificate = evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
        source,
        perturbation_size=2e-4,
    )
    degrees = source.state.basis.mode_degrees[1:]
    orders = source.state.basis.mode_orders[1:]
    field = source.state.field_coefficients
    hessian = np.eye(len(field))

    for order in (-1, 1):
        selected = np.flatnonzero(orders == order)
        tangent = np.array(
            [
                np.sqrt(0.5 * degree * (degree + 1.0))
                * field[np.flatnonzero((degrees == degree) & (orders == 0))[0]]
                for degree in degrees[selected]
            ]
        )
        tangent /= np.linalg.norm(tangent)
        physical = np.array([-tangent[1], tangent[0]])
        hessian[np.ix_(selected, selected)] = (
            1e-3 * np.outer(tangent, tangent)
            - 1e-4 * np.outer(physical, physical)
        )

    fake = replace(
        certificate,
        reduced_hessian=hessian,
        eigenvalues=np.linalg.eigvalsh(hessian),
    )
    monkeypatch.setattr(
        spherical_wlc_solvent,
        "evaluate_chapter6_spherical_wlc_solvent_reduced_hessian",
        lambda residual, perturbation_size: fake,
    )

    result = evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(
        source,
        perturbation_size=2e-4,
        goldstone_tolerance=2e-3,
        curvature_tolerance=0.0,
    )

    assert np.max(np.abs(result.goldstone_curvatures - 1e-3)) < 1e-14
    assert result.minimum_nongoldstone_curvature == pytest.approx(-1e-4)
    assert not result.locally_stable


def test_solvent_axisymmetric_stability_rejects_isotropic_and_rotated_sources(
    degree_four_solvent_competition,
):
    competition = degree_four_solvent_competition
    order_norms = np.array(
        [root.result.state.second_rank_order_norm for root in competition.roots]
    )
    isotropic = competition.roots[int(np.argmin(order_norms))].result
    aligned = _aligned_ordered_index(competition)
    orders = competition.preferred_root.result.state.basis.mode_orders[1:]
    rotated = next(
        root.result
        for index, root in enumerate(competition.roots)
        if index in competition.stationary_indices
        and index != aligned
        and root.result.state.second_rank_order_norm > 0.2
        and np.linalg.norm(root.result.state.field_coefficients[orders != 0])
        > 0.1
    )

    with pytest.raises(ValueError, match="ordered"):
        evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(isotropic)
    with pytest.raises(ValueError, match="axisymmetric"):
        evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(rotated)

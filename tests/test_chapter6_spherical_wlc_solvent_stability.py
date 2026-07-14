from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis
from chromonic.chapter6_spherical_wlc_solvent import (
    chapter6_spherical_wlc_solvent_geometry,
    classify_chapter6_spherical_wlc_solvent_roots,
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

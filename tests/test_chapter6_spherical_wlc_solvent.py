import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import (
    _project_spherical_wlc_seed,
    chapter6_real_apolar_wlc_basis,
)
from chromonic.chapter6_spherical_wlc_solvent import (
    chapter6_spherical_wlc_solvent_geometry,
    evaluate_chapter6_spherical_wlc_solvent_reduced_state,
)
from chromonic.chapter6_spherocylinder import chapter6_spherocylinder_geometry


def _basis():
    sphere = chapter6_full_sphere_quadrature(20, 48)
    return chapter6_real_apolar_wlc_basis(4, sphere)


def _controls():
    return dict(
        molecular_density=1.2,
        beta=1.0,
        stacking_energy=0.0,
        geometry=chapter6_spherical_wlc_solvent_geometry(1.3, 0.08, 0.12),
        persistence_length=8.0,
        solvent_reservoir_chemical_potential=-3.5,
        maier_saupe_strength=0.0,
    )


def test_full_sphere_solvent_geometry_matches_explicit_pair_sums():
    length_unit = 1.3
    diameter = 0.08
    solvent_diameter = 0.12
    lengths = np.array([1, 2, 5, 9], dtype=float)
    densities = np.array([0.17, 0.09, 0.03, 0.011])
    solvent_density = 0.21
    molecular_density = float(np.dot(lengths, densities))
    aggregate_density = float(np.sum(densities))
    geometry = chapter6_spherical_wlc_solvent_geometry(
        length_unit, diameter, solvent_diameter
    )
    explicit = chapter6_spherocylinder_geometry(
        length_unit * lengths, diameter, solvent_diameter
    )

    independent = 0.5 * np.einsum(
        "i,j,ij->", densities, densities, explicit.rod_pair_orientation_independent
    )
    angular_scale = 0.5 * np.einsum(
        "i,j,ij->", densities, densities, explicit.angular_pair_prefactors
    )
    rod_solvent = solvent_density * np.dot(
        densities, explicit.rod_solvent_excluded
    )
    solvent_pair = 0.5 * solvent_density**2 * explicit.solvent_pair_excluded

    assert independent == pytest.approx(
        geometry.aggregate_molecular_coefficient
        * aggregate_density
        * molecular_density
        + geometry.aggregate_aggregate_coefficient * aggregate_density**2
    )
    assert angular_scale == pytest.approx(
        geometry.angular_excluded_scale * molecular_density**2
    )
    assert rod_solvent == pytest.approx(
        solvent_density
        * (
            geometry.solvent_molecular_coefficient * molecular_density
            + geometry.solvent_aggregate_coefficient * aggregate_density
        )
    )
    assert solvent_pair == pytest.approx(
        geometry.solvent_pair_coefficient * solvent_density**2
    )


@pytest.mark.parametrize("kind", ["isotropic", "uniaxial", "biaxial"])
def test_full_sphere_solvent_reduced_state_closes_both_scalars(kind):
    basis = _basis()
    field = np.zeros(len(basis.mode_degrees) - 1)
    directions = basis.quadrature.directions
    if kind == "uniaxial":
        axis = np.array([1.0, 2.0, -1.0])
        axis /= np.linalg.norm(axis)
        field = _project_spherical_wlc_seed(
            basis, (directions @ axis) ** 2, concentration=0.8
        )
    elif kind == "biaxial":
        tensor = np.diag([1.0, -1.0, 0.0])
        field = _project_spherical_wlc_seed(
            basis,
            np.einsum("ni,ij,nj->n", directions, tensor, directions),
            concentration=0.5,
        )

    reduced = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        basis=basis, field_coefficients=field, **_controls()
    )
    state = reduced.result.state

    assert reduced.scalar_closed
    assert reduced.result.activity_residual == pytest.approx(0.0, abs=1e-10)
    assert reduced.result.solvent_residual == pytest.approx(0.0, abs=1e-10)
    assert state.solvent_density > 0.0
    assert state.population.molecular_density == pytest.approx(1.2, rel=3e-12)
    assert state.population.tail_exponent < 0.0
    assert reduced.lower_lambda < state.lambda_effective < reduced.upper_lambda


@pytest.mark.parametrize(
    ("length_unit", "diameter", "solvent_diameter", "message"),
    [
        (0.0, 0.1, 0.1, "length_unit"),
        (1.0, 0.0, 0.1, "rod_diameter"),
        (1.0, 0.1, -0.1, "solvent_diameter"),
    ],
)
def test_full_sphere_solvent_geometry_rejects_invalid_controls(
    length_unit, diameter, solvent_diameter, message
):
    with pytest.raises(ValueError, match=message):
        chapter6_spherical_wlc_solvent_geometry(
            length_unit, diameter, solvent_diameter
        )


def test_full_sphere_solvent_reduced_state_rejects_invalid_solver_controls():
    basis = _basis()
    controls = _controls()
    with pytest.raises(ValueError, match="field_coefficients"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_state(
            basis=basis,
            field_coefficients=np.zeros(2),
            **controls,
        )
    with pytest.raises(ValueError, match="scalar_tolerance"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_state(
            basis=basis,
            field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
            scalar_tolerance=0.0,
            **controls,
        )
    with pytest.raises(ValueError, match="max_iterations"):
        evaluate_chapter6_spherical_wlc_solvent_reduced_state(
            basis=basis,
            field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
            max_iterations=0,
            **controls,
        )

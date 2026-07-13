import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import (
    _project_spherical_wlc_seed,
    chapter6_real_apolar_wlc_basis,
)
from chromonic.chapter6_spherical_wlc_solvent import (
    chapter6_spherical_wlc_solvent_geometry,
    classify_chapter6_spherical_wlc_solvent_roots,
    evaluate_chapter6_spherical_wlc_solvent_isotropic_state,
    evaluate_chapter6_spherical_wlc_solvent_reduced_state,
    solve_chapter6_spherical_wlc_solvent_phase,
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


def test_full_sphere_solvent_semigrand_ledger_and_pressure_identity():
    basis = _basis()
    reduced = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        basis=basis,
        field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
        **_controls(),
    )
    state = reduced.result.state
    base = state.base_state
    geometry = state.geometry
    solvent = state.solvent_density
    molecular = state.target_molecular_density
    aggregate = state.population.aggregate_density
    solvent_ideal = solvent * (np.log(solvent) - 1.0)
    rod_solvent = solvent * (
        geometry.solvent_molecular_coefficient * molecular
        + geometry.solvent_aggregate_coefficient * aggregate
    )
    solvent_pair = geometry.solvent_pair_coefficient * solvent**2
    free_energy = (
        base.free_energy_density + solvent_ideal + rod_solvent + solvent_pair
    )
    omega = (
        free_energy
        - state.solvent_reservoir_chemical_potential * solvent
    )
    physical_lambda = (
        base.physical_lambda
        - geometry.solvent_molecular_coefficient * solvent
    )

    assert state.solvent_ideal_free_energy_density == pytest.approx(solvent_ideal)
    assert state.rod_solvent_free_energy_density == pytest.approx(rod_solvent)
    assert state.solvent_pair_free_energy_density == pytest.approx(solvent_pair)
    assert state.free_energy_density == pytest.approx(free_energy)
    assert state.semi_grand_free_energy_density == pytest.approx(omega)
    assert state.physical_lambda == pytest.approx(physical_lambda)
    assert state.legendre_osmotic_pressure == pytest.approx(
        -omega - physical_lambda * molecular
    )
    assert state.pressure_identity_error == pytest.approx(0.0, abs=1e-9)


def test_full_sphere_solvent_isotropic_state_is_stationary():
    basis = _basis()
    state = evaluate_chapter6_spherical_wlc_solvent_isotropic_state(
        basis=basis, **_controls()
    )

    assert state.max_abs_residual < 1e-9
    assert state.state.second_rank_order_norm < 1e-12
    assert state.state.pressure_identity_error == pytest.approx(0.0, abs=1e-9)


def test_full_sphere_solvent_rotated_ordered_roots_have_equal_scalars():
    basis = _basis()
    controls = dict(
        molecular_density=24.0,
        beta=1.0,
        stacking_energy=0.0,
        geometry=chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1),
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=-4.0,
        maier_saupe_strength=0.0,
    )
    roots = []
    for axis in (
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, -1.0]),
        np.array([1.0, -1.0, 2.0]),
    ):
        axis /= np.linalg.norm(axis)
        seed = _project_spherical_wlc_seed(
            basis,
            (basis.quadrature.directions @ axis) ** 2,
            concentration=6.0,
        )
        root = solve_chapter6_spherical_wlc_solvent_phase(
            basis=basis,
            initial_field_coefficients=seed,
            tolerance=1e-9,
            max_iterations=80,
            **controls,
        )
        assert root.stationary, root.status
        assert root.result.max_abs_residual < 1e-9
        assert root.result.state.second_rank_order_norm > 0.1
        assert root.result.state.population.tail_exponent < 0.0
        assert root.result.state.pressure_identity_error == pytest.approx(
            0.0, abs=1e-9
        )
        roots.append(root)
    for attribute in (
        "semi_grand_free_energy_density",
        "virial_osmotic_pressure",
        "physical_lambda",
        "solvent_density",
    ):
        values = [getattr(root.result.state, attribute) for root in roots]
        assert np.ptp(values) < 2e-9


def test_full_sphere_solvent_dilute_reservoir_recovers_solvent_free_state():
    basis = _basis()
    controls = _controls()
    states = [
        evaluate_chapter6_spherical_wlc_solvent_isotropic_state(
            basis=basis,
            **{
                **controls,
                "solvent_reservoir_chemical_potential": chemical_potential,
            },
        ).state
        for chemical_potential in (-5.0, -10.0, -20.0)
    ]

    assert states[0].solvent_density > states[1].solvent_density > states[2].solvent_density
    assert abs(states[0].physical_lambda - states[0].base_state.physical_lambda) > abs(
        states[1].physical_lambda - states[1].base_state.physical_lambda
    ) > abs(states[2].physical_lambda - states[2].base_state.physical_lambda)


@pytest.fixture(scope="module")
def strong_order_competition():
    basis = _basis()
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


def test_full_sphere_solvent_competition_uses_complete_stability_spectrum(
    strong_order_competition,
):
    competition = strong_order_competition
    isotropic_indices = [
        index
        for index in competition.stationary_indices
        if competition.roots[index].result.state.second_rank_order_norm < 1e-5
    ]

    assert isotropic_indices
    assert competition.minimum_tested_curvatures[isotropic_indices[0]] < 0.0
    assert competition.preferred_root.result.state.second_rank_order_norm > 0.1
    assert competition.tested_local_minimum
    assert competition.sampled_preferred
    assert competition.status == "sampled_preferred_spherical_wlc_solvent_root"
    assert np.nanmax(competition.reduced_hessian_symmetry_errors) < 2e-4


def test_full_sphere_solvent_rotated_ordered_hessian_spectra_are_invariant(
    strong_order_competition,
):
    competition = strong_order_competition
    ordered = [
        index
        for index in competition.stationary_indices
        if competition.roots[index].result.state.second_rank_order_norm > 0.1
    ]
    reference = competition.reduced_hessian_eigenvalues[ordered[0]]

    assert len(ordered) >= 2
    for index in ordered[1:]:
        assert np.allclose(
            competition.reduced_hessian_eigenvalues[index],
            reference,
            rtol=0.0,
            atol=4e-4,
        )


def test_full_sphere_solvent_response_hessian_matches_semigrand_curvature(
    strong_order_competition,
):
    competition = strong_order_competition
    index = competition.preferred_index
    state = competition.roots[index].result.state
    direction = np.arange(1, len(state.field_coefficients) + 1, dtype=float)
    direction /= np.linalg.norm(direction)
    step = 2e-4
    controls = dict(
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
        **controls,
    ).result.state.semi_grand_free_energy_density
    minus = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        field_coefficients=state.field_coefficients - step * direction,
        **controls,
    ).result.state.semi_grand_free_energy_density
    direct = (
        plus - 2.0 * state.semi_grand_free_energy_density + minus
    ) / step**2
    response = float(
        direction @ competition.reduced_hessians[index] @ direction
    )

    assert direct == pytest.approx(response, rel=3e-3, abs=3e-3)

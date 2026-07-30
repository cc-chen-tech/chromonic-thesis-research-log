import json
import importlib.util
import numpy as np
from pathlib import Path
import pytest
import subprocess
import sys

from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import (
    _project_spherical_wlc_seed,
    chapter6_real_apolar_wlc_basis,
)
from chromonic.chapter6_spherical_wlc_solvent import (
    _adjacent_solvent_pressure_changes,
    _solvent_scan_status,
    _spherical_wlc_solvent_branch_signature,
    _spherical_wlc_solvent_invariant_signature,
    chapter6_spherical_wlc_solvent_geometry,
    classify_chapter6_spherical_wlc_solvent_roots,
    evaluate_chapter6_spherical_wlc_solvent_coexistence_point,
    evaluate_chapter6_spherical_wlc_solvent_fractionation,
    evaluate_chapter6_spherical_wlc_solvent_isotropic_state,
    evaluate_chapter6_spherical_wlc_solvent_parent,
    evaluate_chapter6_spherical_wlc_solvent_reduced_state,
    solve_chapter6_spherical_wlc_solvent_phase,
    scan_chapter6_spherical_wlc_solvent_bracket,
    solve_chapter6_spherical_wlc_solvent_coexistence,
)
from chromonic.chapter6_spherocylinder import chapter6_spherocylinder_geometry

_CHECKER_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts/check_chapter6_spherical_wlc_solvent.py"
)
_CHECKER_SPEC = importlib.util.spec_from_file_location(
    "chapter6_spherical_wlc_solvent_checker", _CHECKER_PATH
)
assert _CHECKER_SPEC is not None and _CHECKER_SPEC.loader is not None
_CHECKER_MODULE = importlib.util.module_from_spec(_CHECKER_SPEC)
_CHECKER_SPEC.loader.exec_module(_CHECKER_MODULE)
_report_has_failure = _CHECKER_MODULE._report_has_failure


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
        projections = np.einsum(
            "ni,i->n",
            directions,
            axis,
            optimize=False,
        )
        field = _project_spherical_wlc_seed(
            basis, projections**2, concentration=0.8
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


@pytest.mark.parametrize(
    ("stacking_energy", "minimum_mean_length"),
    [(-6.4, 5.0), (-6.757470245832333, 1.0)],
)
def test_full_sphere_solvent_resolves_reentrant_activity_roots_diagnostically(
    stacking_energy, minimum_mean_length
):
    sphere = chapter6_full_sphere_quadrature(20, 48)
    basis = chapter6_real_apolar_wlc_basis(0, sphere)
    reduced = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        basis=basis,
        molecular_density=100.0,
        field_coefficients=np.zeros(0),
        beta=1.0,
        stacking_energy=stacking_energy,
        geometry=chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 1.0),
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=130.0,
    )

    assert reduced.scalar_root_count == 3
    assert reduced.multiple_scalar_roots
    assert reduced.selected_scalar_slope > 0.0
    assert reduced.result.state.population.mean_length > minimum_mean_length
    assert not reduced.scalar_root_scan_certified
    assert reduced.status == "spherical_wlc_solvent_reentrant_roots_diagnostic"
    assert reduced.scalar_closed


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
        projections = np.einsum(
            "ni,i->n",
            basis.quadrature.directions,
            axis,
            optimize=False,
        )
        seed = _project_spherical_wlc_seed(
            basis,
            projections**2,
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


def test_full_sphere_solvent_signature_is_rotation_invariant_and_biaxial_sensitive():
    basis = _basis()
    directions = basis.quadrature.directions

    def modes(tensor):
        values = np.einsum("ni,ij,nj->n", directions, tensor, directions)
        coefficients = np.einsum(
            "ax,x,x->a",
            basis.basis_values,
            values,
            basis.quadrature.weights,
        )
        coefficients /= np.linalg.norm(coefficients[basis.mode_degrees == 2])
        return coefficients

    uniaxial = np.diag([-0.5, -0.5, 1.0])
    biaxial = np.diag([1.0, -1.0, 0.0])
    axis = np.array([1.0, 2.0, -1.0])
    axis /= np.linalg.norm(axis)
    angle = 0.73
    cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    rotation = (
        np.eye(3)
        + np.sin(angle) * cross
        + (1.0 - np.cos(angle))
        * np.einsum("ij,jk->ik", cross, cross, optimize=False)
    )
    rotated = np.einsum(
        "ij,jk,lk->il",
        rotation,
        uniaxial,
        rotation,
        optimize=False,
    )
    signature = _spherical_wlc_solvent_invariant_signature(basis, modes(uniaxial))
    rotated_signature = _spherical_wlc_solvent_invariant_signature(
        basis, modes(rotated)
    )
    biaxial_signature = _spherical_wlc_solvent_invariant_signature(
        basis, modes(biaxial)
    )

    assert np.allclose(signature, rotated_signature, atol=2e-12)
    assert signature[0] == pytest.approx(biaxial_signature[0], abs=2e-12)
    assert np.max(np.abs(signature - biaxial_signature)) > 0.1
    assert not np.allclose(
        _spherical_wlc_solvent_branch_signature(basis, modes(uniaxial)),
        _spherical_wlc_solvent_branch_signature(basis, modes(rotated)),
        atol=1e-6,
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
        np.einsum(
            "i,ij,j->",
            direction,
            competition.reduced_hessians[index],
            direction,
            optimize=False,
        )
    )

    assert direct == pytest.approx(response, rel=3e-3, abs=3e-3)


def test_full_sphere_solvent_coexistence_point_eliminates_monomer_multiplier():
    basis = _basis()
    geometry = chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1)
    axis = np.array([0.0, 0.0, 1.0])
    projections = np.einsum(
        "ni,i->n",
        basis.quadrature.directions,
        axis,
        optimize=False,
    )
    seed = _project_spherical_wlc_seed(
        basis,
        projections**2,
        concentration=6.0,
    )
    nematic = solve_chapter6_spherical_wlc_solvent_phase(
        basis=basis,
        molecular_density=24.0,
        initial_field_coefficients=seed,
        beta=1.0,
        stacking_energy=0.0,
        geometry=geometry,
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=-4.0,
        tolerance=1e-9,
    )
    point = evaluate_chapter6_spherical_wlc_solvent_coexistence_point(nematic)

    assert abs(point.multiplier_residual) < 1e-10
    assert point.pressure_residual == pytest.approx(
        point.isotropic.state.virial_osmotic_pressure
        - point.nematic.result.state.virial_osmotic_pressure
    )
    assert point.isotropic.state.solvent_chemical_potential == pytest.approx(-4.0)
    assert point.nematic.result.state.solvent_chemical_potential == pytest.approx(-4.0)
    assert point.isotropic.state.target_molecular_density < 24.0
    assert point.nematic_order_parameter > 0.1
    assert point.tails_normalizable
    assert not point.sampled_preferred
    assert not point.tested_local_minimum


def test_full_sphere_solvent_scan_requires_decreasing_adjacent_samples():
    basis = _basis()
    with pytest.raises(ValueError, match="strictly decreasing"):
        scan_chapter6_spherical_wlc_solvent_bracket(
            basis=basis,
            nematic_molecular_densities=np.array([23.0, 24.0]),
            beta=1.0,
            stacking_energy=0.0,
            geometry=chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1),
            persistence_length=10.0,
            solvent_reservoir_chemical_potential=-4.0,
        )
    valid = np.array([True, False, True])
    pressures = np.array([-1.0, np.nan, 1.0])
    assert _adjacent_solvent_pressure_changes(valid, pressures) == ()


@pytest.mark.parametrize(
    ("valid_count", "total_count", "changes", "expected"),
    [
        (1, 3, (), "insufficient_valid_stationary_samples"),
        (2, 3, (), "stationary_sample_sequence_interrupted"),
        (3, 3, (), "pressure_bracket_not_found_on_stationary_samples"),
        (
            2,
            2,
            ((0, 1),),
            "pressure_bracket_found_between_adjacent_stationary_samples",
        ),
    ],
)
def test_full_sphere_solvent_scan_statuses_are_explicit(
    valid_count, total_count, changes, expected
):
    assert _solvent_scan_status(valid_count, total_count, changes) == expected


@pytest.fixture(scope="module")
def solvent_coexistence_evidence():
    basis = _basis()
    scan = scan_chapter6_spherical_wlc_solvent_bracket(
        basis=basis,
        nematic_molecular_densities=np.array([24.0, 23.0]),
        beta=1.0,
        stacking_energy=0.0,
        geometry=chapter6_spherical_wlc_solvent_geometry(1.0, 0.05, 0.1),
        persistence_length=10.0,
        solvent_reservoir_chemical_potential=-4.0,
        phase_tolerance=2e-8,
    )
    root = solve_chapter6_spherical_wlc_solvent_coexistence(
        scan,
        coexistence_tolerance=2e-8,
        phase_tolerance=1e-8,
    )
    return scan, root


def test_full_sphere_solvent_pressure_root_matches_refined_axisymmetric_window(
    solvent_coexistence_evidence,
):
    scan, root = solvent_coexistence_evidence
    isotropic = root.result.isotropic.state
    nematic = root.result.nematic.result.state

    assert scan.pressure_bracket_found, scan.status
    assert root.converged, root.status
    assert abs(root.result.multiplier_residual) < 2e-8
    assert abs(root.result.pressure_residual) < 2e-8
    assert isotropic.target_molecular_density == pytest.approx(21.27, abs=0.15)
    assert nematic.target_molecular_density == pytest.approx(23.65, abs=0.15)
    assert isotropic.solvent_density == pytest.approx(0.0125, abs=8e-4)
    assert nematic.solvent_density == pytest.approx(0.0120, abs=8e-4)
    assert nematic.second_rank_order_norm > 0.45


def test_full_sphere_solvent_fractionation_and_parent_close_exact_moments(
    solvent_coexistence_evidence,
):
    _, root = solvent_coexistence_evidence
    fractionation = evaluate_chapter6_spherical_wlc_solvent_fractionation(
        root, np.arange(1, 301, dtype=int)
    )
    isotropic = root.result.isotropic.state
    nematic = root.result.nematic.result.state

    assert fractionation.mean_length_ratio > 1.0
    assert fractionation.tail_enrichment_exponent > 0.0
    assert fractionation.enrichment_ratios[-1] > 1.0
    assert fractionation.isotropic_aggregate_reconstruction_error < 1e-10
    assert fractionation.nematic_aggregate_reconstruction_error < 1e-10
    assert fractionation.isotropic_molecular_reconstruction_error < 1e-10
    assert fractionation.nematic_molecular_reconstruction_error < 1e-10
    for density, expected_nematic_fraction in (
        (isotropic.target_molecular_density, 0.0),
        (0.5 * (isotropic.target_molecular_density + nematic.target_molecular_density), 0.5),
        (nematic.target_molecular_density, 1.0),
    ):
        expected_solvent = (
            (1.0 - expected_nematic_fraction) * isotropic.solvent_density
            + expected_nematic_fraction * nematic.solvent_density
        )
        parent = evaluate_chapter6_spherical_wlc_solvent_parent(
            root, density, parent_solvent_density=expected_solvent
        )
        assert parent.nematic_volume_fraction == pytest.approx(expected_nematic_fraction)
        assert parent.molecular_reconstruction_error < 1e-12
        assert parent.solvent_reconstruction_error < 1e-12
    with pytest.raises(ValueError, match="coexistence interval"):
        evaluate_chapter6_spherical_wlc_solvent_parent(
            root, isotropic.target_molecular_density - 1.0
        )


def test_full_sphere_solvent_checker_reports_skipped_work_explicitly():
    project = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            str(project / "scripts/check_chapter6_spherical_wlc_solvent.py"),
            "--smoke",
        ],
        cwd=project,
        env={**__import__("os").environ, "PYTHONPATH": f"{project / 'src'}:{project}"},
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(completed.stdout)

    assert report["degree4"]["status"] == "smoke_passed"
    assert report["degree8"]["status"] == "skipped"
    assert report["reservoir_scan"]["status"] == "skipped"


def test_full_sphere_solvent_checker_distinguishes_failure_from_bounded_result():
    assert _report_has_failure({"status": "verification_failed"})
    assert _report_has_failure(
        {"cases": {"one": {"status": "verification_failed"}}}
    )
    assert not _report_has_failure({"status": "bounded_no_bracket"})
    assert not _report_has_failure({"status": "skipped"})

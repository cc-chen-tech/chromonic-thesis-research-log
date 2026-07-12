import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_bifurcation import (
    evaluate_chapter5_wlc_bifurcation,
    solve_chapter5_wlc_infinite_spinodal,
)
from chromonic.chapter5_wlc_spherical_bifurcation import (
    chapter5_wlc_unified_effective_excluded_volume_scale,
    chapter5_wlc_unified_high_stiffness_spinodal,
    chapter5_wlc_unified_rigid_spinodal,
    evaluate_chapter5_wlc_spherical_spectrum,
    solve_chapter5_wlc_unified_infinite_spinodal,
)
from chromonic.chapter6_spherocylinder import (
    evaluate_chapter6_spherocylinder_phase_residual,
    solve_chapter6_spherocylinder_phase,
)


def _spectrum(maier_saupe_strength=0.4):
    return evaluate_chapter5_wlc_spherical_spectrum(
        molecular_density=2.0,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        maier_saupe_strength=maier_saupe_strength,
        persistence_length=10.0,
        angular_degrees=(2, 4, 6),
    )


def test_nonaxisymmetric_y22_obeys_full_sphere_onsager_and_p2_eigenvalues():
    nodes, node_weights = np.polynomial.legendre.leggauss(48)
    azimuth_count = 192
    azimuths = 2.0 * np.pi * np.arange(azimuth_count) / azimuth_count
    transverse = np.sqrt(1.0 - nodes[:, None] ** 2)
    x = (transverse * np.cos(azimuths)[None, :]).ravel()
    y = (transverse * np.sin(azimuths)[None, :]).ravel()
    z = np.broadcast_to(
        nodes[:, None],
        (len(nodes), azimuth_count),
    ).ravel()
    weights = np.broadcast_to(
        (node_weights / (2.0 * azimuth_count))[:, None],
        (len(nodes), azimuth_count),
    ).ravel()
    y22_real = 0.5 * np.sqrt(15.0) * (x**2 - y**2)
    targets = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)],
            [0.3, 0.4, np.sqrt(0.75)],
        ]
    )

    assert np.dot(weights, y22_real**2) == pytest.approx(1.0, abs=2e-13)
    for target in targets:
        dot = target[0] * x + target[1] * y + target[2] * z
        target_y22 = 0.5 * np.sqrt(15.0) * (
            target[0] ** 2 - target[1] ** 2
        )
        onsager_action = np.dot(
            weights,
            np.sqrt(np.maximum(0.0, 1.0 - dot**2)) * y22_real,
        )
        p2_action = np.dot(
            weights,
            0.5 * (3.0 * dot**2 - 1.0) * y22_real,
        )

        assert onsager_action == pytest.approx(
            -np.pi * target_y22 / 32.0,
            abs=5e-6,
        )
        assert p2_action == pytest.approx(target_y22 / 5.0, abs=2e-13)


def test_spherical_spectrum_has_exact_rotational_degeneracies():
    spectrum = _spectrum()

    assert spectrum.degree_degeneracies.tolist() == [5, 9, 13]
    assert len(spectrum.mode_degrees) == 27
    assert np.array_equal(spectrum.mode_orders[:5], np.arange(-2, 3))
    assert spectrum.leading_degree == 2
    assert spectrum.leading_degeneracy == 5
    for index, degree in enumerate(spectrum.axisymmetric_state.angular_degrees):
        selected = spectrum.mode_degrees == degree
        assert np.count_nonzero(selected) == 2 * degree + 1
        assert np.all(
            spectrum.mode_onsager_eigenvalues[selected]
            == spectrum.axisymmetric_state.onsager_eigenvalues[index]
        )
        assert np.all(
            spectrum.mode_susceptibility_densities[selected]
            == spectrum.axisymmetric_state.modal_susceptibility_densities[index]
        )
        assert np.all(
            spectrum.mode_total_gains[selected]
            == spectrum.degree_total_gains[index]
        )
        assert np.all(
            spectrum.mode_residual_eigenvalues[selected]
            == spectrum.degree_residual_eigenvalues[index]
        )


def test_finite_wlc_susceptibility_density_matches_direct_analytic_sum():
    spectrum = _spectrum()
    state = spectrum.axisymmetric_state
    for index, degree in enumerate(state.angular_degrees):
        rate = degree * (degree + 1.0) / (2.0 * state.persistence_length)
        scaled = rate * state.lengths
        chain_response = (
            2.0
            * state.lengths
            * (scaled - 1.0 + np.exp(-scaled))
            / scaled**2
        )
        direct = np.dot(
            state.lengths * state.aggregate_densities,
            chain_response,
        )

        assert state.modal_susceptibility_densities[index] == pytest.approx(
            direct,
            rel=3e-15,
        )


def test_zero_meanfield_spherical_spectrum_recovers_axisymmetric_gains():
    spherical = _spectrum(maier_saupe_strength=0.0)
    axisymmetric = evaluate_chapter5_wlc_bifurcation(
        molecular_density=2.0,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_degrees=(2, 4, 6),
    )

    assert np.allclose(spherical.degree_onsager_gains, axisymmetric.modal_gains)
    assert np.all(spherical.degree_meanfield_gains == 0.0)
    assert np.allclose(spherical.degree_total_gains, axisymmetric.modal_gains)


@pytest.mark.parametrize(
    ("excluded", "strength", "degrees", "message"),
    [
        (-0.1, 0.2, (2,), "excluded_volume_scale"),
        (0.1, -0.2, (2,), "maier_saupe_strength"),
        (0.0, 0.0, (2,), "at least one"),
        (0.1, 0.2, (2, 3), "angular_degrees"),
        (0.1, 0.2, (2, 2), "angular_degrees"),
    ],
)
def test_spherical_spectrum_rejects_invalid_controls(
    excluded,
    strength,
    degrees,
    message,
):
    with pytest.raises((ValueError, TypeError), match=message):
        evaluate_chapter5_wlc_spherical_spectrum(
            molecular_density=2.0,
            length_cutoff=20,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=excluded,
            maier_saupe_strength=strength,
            persistence_length=10.0,
            angular_degrees=degrees,
        )


@pytest.mark.parametrize(
    ("excluded", "strength", "persistence"),
    [(1.0, 0.0, 10.0), (0.0, 0.4, 10.0), (0.7, 0.4, 3.0)],
)
def test_unified_spinodal_equals_onsager_root_at_effective_scale(
    excluded,
    strength,
    persistence,
):
    effective = chapter5_wlc_unified_effective_excluded_volume_scale(
        excluded,
        strength,
    )
    unified = solve_chapter5_wlc_unified_infinite_spinodal(
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=excluded,
        maier_saupe_strength=strength,
        persistence_length=persistence,
    )
    reference = solve_chapter5_wlc_infinite_spinodal(
        beta=1.0,
        stacking_energy=0.3,
        excluded_volume_scale=effective,
        persistence_length=persistence,
    )

    assert effective == pytest.approx(
        excluded + 16.0 * strength / (5.0 * np.pi)
    )
    assert unified.molecular_density == pytest.approx(
        reference.molecular_density,
        rel=2e-14,
    )
    assert unified.geometric_ratio == pytest.approx(reference.geometric_ratio)
    assert unified.mean_length == pytest.approx(reference.mean_length)
    assert unified.total_gain == pytest.approx(1.0, abs=2e-12)
    assert unified.onsager_gain + unified.meanfield_gain == pytest.approx(
        unified.total_gain
    )
    if excluded == 0.0:
        assert unified.onsager_gain == 0.0
        assert unified.meanfield_gain == pytest.approx(1.0, abs=2e-12)


def test_unified_rigid_spinodal_satisfies_closed_moment_equation():
    excluded = 0.7
    strength = 0.4
    beta = 1.0
    stacking = 0.3
    rigid = chapter5_wlc_unified_rigid_spinodal(
        beta=beta,
        stacking_energy=stacking,
        excluded_volume_scale=excluded,
        maier_saupe_strength=strength,
    )
    prefactor = np.exp(-beta * stacking)
    lhs = (
        np.pi * excluded / 16.0 + strength / 5.0
    ) * rigid.molecular_density * np.sqrt(
        1.0 + 4.0 * rigid.molecular_density / prefactor
    )

    assert lhs == pytest.approx(1.0, abs=2e-12)
    assert np.isinf(rigid.persistence_length)
    assert rigid.total_gain == pytest.approx(1.0, abs=2e-12)


def test_unified_high_stiffness_formula_has_second_order_remainder():
    errors = []
    for persistence in (2000.0, 4000.0):
        exact = solve_chapter5_wlc_unified_infinite_spinodal(
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            maier_saupe_strength=0.4,
            persistence_length=persistence,
        )
        asymptotic = chapter5_wlc_unified_high_stiffness_spinodal(
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            maier_saupe_strength=0.4,
            persistence_length=persistence,
        )
        errors.append(abs(exact.molecular_density - asymptotic))

    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.08)


def test_unified_p2_eigenvalue_matches_chapter6_phase_residual_jacobian():
    basis = even_legendre_wlc_basis(8, 96)
    indices = np.arange(1, 7, dtype=float)
    diameter = 0.05
    strength = 0.3
    solvent_mu = -0.5
    root = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=indices,
        molecular_density=0.2,
        initial_field_coefficients=np.zeros(4),
        initial_monomer_chemical_potential_effective=-1.0,
        initial_log_aggregate_density=-2.0,
        initial_log_solvent_density=-1.0,
        solvent_reservoir_chemical_potential=solvent_mu,
        beta=1.0,
        stacking_energy=0.3,
        length_unit=1.0,
        rod_diameter=diameter,
        solvent_diameter=0.2,
        maier_saupe_strength=strength,
        tolerance=1e-11,
        max_iterations=80,
    )
    state = root.result.state
    step = 1e-6

    def field_residual(amplitude):
        field = np.zeros(4)
        field[0] = amplitude
        return evaluate_chapter6_spherocylinder_phase_residual(
            basis=basis,
            length_indices=indices,
            molecular_density=state.molecular_density,
            field_coefficients=field,
            monomer_chemical_potential_effective=(
                root.result.monomer_chemical_potential_effective
            ),
            log_aggregate_density=np.log(state.aggregate_density),
            log_solvent_density=np.log(state.solvent_density),
            solvent_reservoir_chemical_potential=solvent_mu,
            beta=1.0,
            stacking_energy=0.3,
            length_unit=1.0,
            rod_diameter=diameter,
            solvent_diameter=0.2,
            maier_saupe_strength=strength,
        ).field_residuals[0]

    numerical = (field_residual(step) - field_residual(-step)) / (2.0 * step)
    susceptibility_density = float(
        np.dot(indices**2, state.aggregate_densities)
    )
    expected = 1.0 - (
        np.pi * diameter / 16.0 + strength / 5.0
    ) * susceptibility_density

    assert root.converged
    assert numerical == pytest.approx(expected, abs=2e-7)

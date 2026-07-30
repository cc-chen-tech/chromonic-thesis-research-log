import numpy as np
import pytest

from chromonic.chapter6_wlc_parsons_lee_asymptotics import (
    chapter6_wlc_parsons_lee_geometry,
    evaluate_chapter6_wlc_parsons_lee_dense_scaling,
    evaluate_chapter6_wlc_parsons_lee_hard_core,
    solve_chapter6_wlc_parsons_lee_rigid_asymptote,
)


def _reference_asymptote(maier_saupe_strength=0.02):
    return solve_chapter6_wlc_parsons_lee_rigid_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        solvent_reservoir_chemical_potential=-4.0,
        maier_saupe_strength=maier_saupe_strength,
    )


def test_parsons_lee_geometry_matches_spherocylinder_coefficients():
    length = 1.3
    diameter = 0.2
    solvent_diameter = 0.1
    geometry = chapter6_wlc_parsons_lee_geometry(
        length,
        diameter,
        solvent_diameter,
    )
    summed = diameter + solvent_diameter

    assert geometry.angular_excluded_scale == pytest.approx(
        diameter * length**2
    )
    assert geometry.rod_length_pair_coefficient == pytest.approx(
        np.pi * diameter**2 * length
    )
    assert geometry.rod_end_pair_coefficient == pytest.approx(
        2.0 * np.pi * diameter**3 / 3.0
    )
    assert geometry.rod_solvent_length_coefficient == pytest.approx(
        np.pi * summed**2 * length / 4.0
    )
    assert geometry.rod_solvent_constant == pytest.approx(
        np.pi * summed**3 / 6.0
    )
    assert geometry.solvent_pair_excluded == pytest.approx(
        4.0 * np.pi * solvent_diameter**3 / 3.0
    )
    assert geometry.molecular_packing_volume == pytest.approx(
        np.pi * diameter**2 * length / 4.0
    )
    assert geometry.aggregate_packing_volume == pytest.approx(
        np.pi * diameter**3 / 6.0
    )
    assert geometry.solvent_packing_volume == pytest.approx(
        np.pi * solvent_diameter**3 / 6.0
    )


def test_parsons_lee_hard_core_derivatives_match_finite_differences():
    geometry = chapter6_wlc_parsons_lee_geometry(1.0, 0.2, 0.1)
    state = evaluate_chapter6_wlc_parsons_lee_hard_core(
        geometry,
        molecular_density=1.7,
        aggregate_density=0.6,
        solvent_density=0.08,
    )
    values = np.array([1.7, 0.6, 0.08])
    numerical = []
    for index in range(3):
        step = 1e-6
        plus = values.copy()
        minus = values.copy()
        plus[index] += step
        minus[index] -= step
        plus_state = evaluate_chapter6_wlc_parsons_lee_hard_core(
            geometry,
            molecular_density=plus[0],
            aggregate_density=plus[1],
            solvent_density=plus[2],
        )
        minus_state = evaluate_chapter6_wlc_parsons_lee_hard_core(
            geometry,
            molecular_density=minus[0],
            aggregate_density=minus[1],
            solvent_density=minus[2],
        )
        numerical.append(
            (plus_state.free_energy_density - minus_state.free_energy_density)
            / (2.0 * step)
        )

    assert np.allclose(
        numerical,
        (
            state.molecular_chemical_potential,
            state.aggregate_chemical_potential,
            state.solvent_chemical_potential,
        ),
        rtol=2e-9,
        atol=2e-10,
    )
    legendre_pressure = (
        1.7 * state.molecular_chemical_potential
        + 0.6 * state.aggregate_chemical_potential
        + 0.08 * state.solvent_chemical_potential
        - state.free_energy_density
    )
    assert state.osmotic_pressure == pytest.approx(
        legendre_pressure,
        rel=2e-13,
    )


def test_parsons_lee_pure_sphere_limit_is_carnahan_starling():
    geometry = chapter6_wlc_parsons_lee_geometry(1.0, 0.2, 0.3)
    solvent_density = 2.0
    state = evaluate_chapter6_wlc_parsons_lee_hard_core(
        geometry,
        molecular_density=0.0,
        aggregate_density=0.0,
        solvent_density=solvent_density,
    )
    eta = state.packing_fraction
    cs_free_per_particle = (4.0 * eta - 3.0 * eta**2) / (1.0 - eta) ** 2
    cs_pressure_per_particle = (
        (1.0 + eta + eta**2 - eta**3) / (1.0 - eta) ** 3 - 1.0
    )

    assert state.free_energy_density / solvent_density == pytest.approx(
        cs_free_per_particle,
        rel=2e-13,
    )
    assert state.osmotic_pressure / solvent_density == pytest.approx(
        cs_pressure_per_particle,
        rel=2e-13,
    )


def test_parsons_lee_rigid_isotropic_root_closes_dense_matching():
    asymptote = _reference_asymptote()

    assert asymptote.max_abs_isotropic_residual < 2e-11
    assert asymptote.isotropic_molecular_density == pytest.approx(
        0.00621029521659,
        rel=2e-10,
    )
    assert asymptote.isotropic_aggregate_density == pytest.approx(
        0.00617219599885,
        rel=2e-10,
    )
    assert asymptote.isotropic_solvent_density == pytest.approx(
        0.0183120243620,
        rel=2e-10,
    )
    assert asymptote.isotropic_osmotic_pressure == pytest.approx(
        0.0244889579010,
        rel=2e-10,
    )
    assert asymptote.isotropic_monomer_chemical_potential == pytest.approx(
        asymptote.dense_monomer_chemical_potential,
        abs=2e-11,
    )
    assert asymptote.dense_monomer_chemical_potential == pytest.approx(
        -5.09291009498,
        rel=2e-10,
    )
    assert asymptote.close_packing_molecular_density == pytest.approx(
        4.0 / (np.pi * 0.05**2),
        rel=2e-13,
    )


def test_parsons_lee_rigid_root_skips_nonphysical_high_density_seed():
    asymptote = solve_chapter6_wlc_parsons_lee_rigid_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.5,
        solvent_diameter=0.1,
        solvent_reservoir_chemical_potential=-4.0,
        maier_saupe_strength=0.02,
    )

    assert asymptote.max_abs_isotropic_residual < 1e-10
    assert 0.0 < asymptote.isotropic_packing_fraction < 1.0


def test_parsons_lee_dense_constants_close_pressure_balance():
    asymptote = _reference_asymptote()
    geometry = asymptote.geometry

    reconstructed = (
        asymptote.dense_pressure_coefficient
        * asymptote.free_volume_amplitude ** (-7.0 / 3.0)
    )
    assert reconstructed == pytest.approx(
        asymptote.required_dense_hard_core_pressure,
        rel=2e-13,
    )
    assert asymptote.required_dense_hard_core_pressure == pytest.approx(
        asymptote.isotropic_osmotic_pressure
        + 0.5
        * asymptote.maier_saupe_strength
        * asymptote.length_unit**2
        * asymptote.close_packing_molecular_density**2,
        rel=2e-13,
    )
    assert asymptote.free_volume_amplitude == pytest.approx(
        1.15403485506,
        rel=2e-10,
    )
    assert asymptote.localization_amplitude == pytest.approx(
        4.15602487546,
        rel=2e-10,
    )
    assert asymptote.log_mean_length_amplitude == pytest.approx(
        geometry.rod_length_pair_coefficient
        * asymptote.close_packing_molecular_density
        / (8.0 * asymptote.free_volume_amplitude**2),
        rel=2e-13,
    )
    assert asymptote.solvent_log_depletion_amplitude == pytest.approx(
        geometry.rod_solvent_length_coefficient
        * asymptote.close_packing_molecular_density
        / (4.0 * asymptote.free_volume_amplitude**2),
        rel=2e-13,
    )
    assert asymptote.log_mean_length_amplitude == pytest.approx(
        0.375432748179,
        rel=2e-10,
    )
    assert asymptote.solvent_log_depletion_amplitude == pytest.approx(
        1.68944736680,
        rel=2e-10,
    )


def test_parsons_lee_dense_scaling_has_close_packing_powers():
    asymptote = _reference_asymptote()
    low = evaluate_chapter6_wlc_parsons_lee_dense_scaling(
        asymptote,
        persistence_length=1e7,
    )
    high = evaluate_chapter6_wlc_parsons_lee_dense_scaling(
        asymptote,
        persistence_length=1e14,
    )
    scale = 1e7

    assert high.free_volume_fraction / low.free_volume_fraction == pytest.approx(
        scale ** (-1.0 / 7.0)
    )
    assert high.localization_parameter / low.localization_parameter == pytest.approx(
        scale ** (6.0 / 7.0)
    )
    assert high.order_parameter_defect / low.order_parameter_defect == pytest.approx(
        scale ** (-6.0 / 7.0)
    )
    assert high.modal_scale / low.modal_scale == pytest.approx(
        scale ** (3.0 / 7.0)
    )
    assert high.packing_fraction > low.packing_fraction
    assert high.molecular_density < asymptote.close_packing_molecular_density
    assert high.leading_log_mean_length > low.leading_log_mean_length
    assert high.nematic_solvent_log_density < low.nematic_solvent_log_density
    assert high.leading_log_mean_length / low.leading_log_mean_length == pytest.approx(
        scale ** (2.0 / 7.0)
    )
    low_depletion = (
        asymptote.solvent_reservoir_chemical_potential
        - low.nematic_solvent_log_density
    )
    high_depletion = (
        asymptote.solvent_reservoir_chemical_potential
        - high.nematic_solvent_log_density
    )
    assert high_depletion / low_depletion == pytest.approx(
        scale ** (2.0 / 7.0)
    )


def test_parsons_lee_rigid_asymptote_rejects_invalid_geometry():
    with pytest.raises(ValueError, match="rod_diameter"):
        solve_chapter6_wlc_parsons_lee_rigid_asymptote(
            beta=1.0,
            stacking_energy=0.0,
            length_unit=1.0,
            rod_diameter=0.0,
            solvent_diameter=0.1,
            solvent_reservoir_chemical_potential=-4.0,
            maier_saupe_strength=0.02,
        )

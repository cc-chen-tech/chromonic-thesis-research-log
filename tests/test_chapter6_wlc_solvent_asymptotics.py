import numpy as np
import pytest

from chromonic.chapter6_wlc_solvent_asymptotics import (
    chapter6_wlc_solvent_fixed_meanfield_persistence_ceiling,
    evaluate_chapter6_wlc_solvent_meanfield_branch_scaling,
    evaluate_chapter6_wlc_solvent_meanfield_crossover,
    evaluate_chapter6_wlc_solvent_rigid_scaling,
    solve_chapter6_wlc_solvent_rigid_asymptote,
)
from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_wlc_solvent import (
    evaluate_chapter6_wlc_solvent_phase_residual,
)


def _reference_asymptote():
    return solve_chapter6_wlc_solvent_rigid_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        solvent_reservoir_chemical_potential=-4.0,
    )


def test_wlc_solvent_isotropic_limit_closes_three_equations():
    asymptote = _reference_asymptote()

    assert asymptote.max_abs_isotropic_residual < 2e-11
    assert asymptote.isotropic_molecular_density == pytest.approx(
        5.22743679814,
        rel=2e-10,
    )
    assert asymptote.isotropic_aggregate_density == pytest.approx(
        1.81014576099,
        rel=2e-10,
    )
    assert asymptote.isotropic_solvent_density == pytest.approx(
        0.0166450076658,
        rel=2e-10,
    )
    assert 0.0 < asymptote.isotropic_geometric_ratio < 1.0
    assert asymptote.isotropic_mean_length == pytest.approx(
        2.88785406723,
        rel=2e-10,
    )


def test_wlc_solvent_isotropic_pressure_matches_component_sum():
    asymptote = _reference_asymptote()
    rho = asymptote.isotropic_molecular_density
    rho_a = asymptote.isotropic_aggregate_density
    rho_s = asymptote.isotropic_solvent_density

    independent = (
        rho_a
        + rho_s
        + 0.25 * np.pi * asymptote.angular_excluded_scale * rho**2
        + np.pi * asymptote.rod_diameter**2 * asymptote.length_unit * rho * rho_a
        + 2.0 * np.pi * asymptote.rod_diameter**3 * rho_a**2 / 3.0
        + rho_s
        * (
            asymptote.rod_solvent_length_coefficient * rho
            + asymptote.rod_solvent_constant * rho_a
        )
        + 0.5 * asymptote.solvent_pair_excluded * rho_s**2
    )

    assert asymptote.isotropic_osmotic_pressure == pytest.approx(
        independent,
        rel=2e-13,
    )
    assert asymptote.isotropic_osmotic_pressure == pytest.approx(
        2.97665097148,
        rel=2e-10,
    )


def test_wlc_solvent_isotropic_limit_closes_original_phase_residual():
    asymptote = _reference_asymptote()
    basis = even_legendre_wlc_basis(8, 64)
    phase = evaluate_chapter6_wlc_solvent_phase_residual(
        basis=basis,
        length_indices=np.arange(1, 201, dtype=float),
        molecular_density=asymptote.isotropic_molecular_density,
        field_coefficients=np.zeros(4),
        monomer_chemical_potential_effective=np.log(
            asymptote.isotropic_geometric_ratio
        ),
        log_aggregate_density=np.log(asymptote.isotropic_aggregate_density),
        log_solvent_density=np.log(asymptote.isotropic_solvent_density),
        solvent_reservoir_chemical_potential=(
            asymptote.solvent_reservoir_chemical_potential
        ),
        beta=asymptote.beta,
        stacking_energy=asymptote.stacking_energy,
        length_unit=asymptote.length_unit,
        rod_diameter=asymptote.rod_diameter,
        solvent_diameter=asymptote.solvent_diameter,
        persistence_length=10.0,
    )

    assert phase.max_abs_residual < 2e-11
    assert phase.monomer_chemical_potential == pytest.approx(0.0, abs=2e-11)


def test_wlc_solvent_rigid_prefactors_close_mass_and_pressure_balances():
    asymptote = _reference_asymptote()
    q = asymptote.stacking_prefactor
    leading_mass = (
        2.0 * q * asymptote.mean_length_amplitude**2 / asymptote.localization_amplitude
    )
    leading_pressure = (
        asymptote.angular_excluded_scale
        * asymptote.nematic_density_amplitude**2
        * np.sqrt(np.pi / (2.0 * asymptote.localization_amplitude))
    )

    assert leading_mass == pytest.approx(
        asymptote.nematic_density_amplitude,
        rel=2e-13,
    )
    assert leading_pressure == pytest.approx(
        asymptote.isotropic_osmotic_pressure,
        rel=2e-13,
    )
    assert asymptote.nematic_density_amplitude == pytest.approx(
        6.24493282242,
        rel=2e-10,
    )
    assert asymptote.mean_length_amplitude == pytest.approx(
        1.45079636309,
        rel=2e-10,
    )
    assert asymptote.chain_length_stretched_exponential_amplitude == pytest.approx(
        0.5
        * np.pi
        * asymptote.rod_diameter**2
        * asymptote.length_unit
        * asymptote.nematic_density_amplitude,
        rel=2e-13,
    )


def test_wlc_solvent_rigid_scaling_has_derived_powers_and_expulsion():
    asymptote = _reference_asymptote()
    low = evaluate_chapter6_wlc_solvent_rigid_scaling(asymptote, 100.0)
    high = evaluate_chapter6_wlc_solvent_rigid_scaling(asymptote, 10000.0)
    scale = 100.0
    exponential_ratio = np.exp(
        asymptote.chain_length_stretched_exponential_amplitude
        * (10000.0 ** (1.0 / 5.0) - 100.0 ** (1.0 / 5.0))
    )

    assert (
        high.nematic_molecular_density / low.nematic_molecular_density
        == pytest.approx(scale ** (1.0 / 5.0))
    )
    assert high.nematic_mean_length / low.nematic_mean_length == pytest.approx(
        scale**0.5 * exponential_ratio
    )
    assert high.tail_gap / low.tail_gap == pytest.approx(
        scale**-0.5 / exponential_ratio
    )
    assert high.order_parameter_defect / low.order_parameter_defect == pytest.approx(
        scale ** (-4.0 / 5.0)
    )
    assert high.modal_scale / low.modal_scale == pytest.approx(scale ** (2.0 / 5.0))
    assert (
        high.nematic_aggregate_density / low.nematic_aggregate_density
        == pytest.approx(scale ** (-3.0 / 10.0) / exponential_ratio)
    )
    assert (
        high.rod_length_pair_pressure / low.rod_length_pair_pressure
        == pytest.approx(scale ** (-1.0 / 10.0) / exponential_ratio)
    )
    assert high.rod_end_pair_pressure / low.rod_end_pair_pressure == pytest.approx(
        scale ** (-3.0 / 5.0) / exponential_ratio**2
    )
    assert high.nematic_solvent_log_density < low.nematic_solvent_log_density
    assert high.nematic_solvent_density < low.nematic_solvent_density
    assert high.nematic_solvent_log_density == pytest.approx(
        asymptote.solvent_reservoir_chemical_potential
        - asymptote.rod_solvent_length_coefficient * high.nematic_molecular_density
        - asymptote.rod_solvent_constant * high.nematic_aggregate_density,
        abs=2e-14,
    )


def test_wlc_solvent_rigid_asymptote_validates_physical_parameters():
    with pytest.raises(ValueError, match="rod_diameter"):
        solve_chapter6_wlc_solvent_rigid_asymptote(
            beta=1.0,
            stacking_energy=0.0,
            length_unit=1.0,
            rod_diameter=0.0,
            solvent_diameter=0.1,
            solvent_reservoir_chemical_potential=-4.0,
        )
    with pytest.raises(ValueError, match="solvent_diameter"):
        solve_chapter6_wlc_solvent_rigid_asymptote(
            beta=1.0,
            stacking_energy=0.0,
            length_unit=1.0,
            rod_diameter=0.05,
            solvent_diameter=-0.1,
            solvent_reservoir_chemical_potential=-4.0,
        )


def test_meanfield_crossover_recovers_onsager_amplitude_at_zero_strength():
    asymptote = _reference_asymptote()
    crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )

    assert crossover.branch_exists
    assert crossover.density_amplitudes == pytest.approx(
        (asymptote.nematic_density_amplitude,),
        rel=2e-13,
    )
    assert np.isinf(crossover.turning_density_amplitude)
    assert crossover.status == "meanfield_crossover_onsager_limit"


def test_meanfield_crossover_has_two_subcritical_roots_and_double_root():
    asymptote = _reference_asymptote()
    reference = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    subcritical = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.5
        * reference.critical_scaled_maier_saupe_strength,
    )
    critical = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=(reference.critical_scaled_maier_saupe_strength),
    )

    assert subcritical.branch_exists
    assert len(subcritical.density_amplitudes) == 2
    lower, upper = subcritical.density_amplitudes
    assert lower < subcritical.turning_density_amplitude < upper
    for density in subcritical.density_amplitudes:
        assert subcritical.pressure_coefficient * density ** (5.0 / 3.0) - (
            0.5
            * subcritical.scaled_maier_saupe_strength
            * asymptote.length_unit**2
            * density**2
        ) == pytest.approx(asymptote.isotropic_osmotic_pressure, abs=2e-11)

    assert critical.branch_exists
    assert critical.status == "meanfield_crossover_saddle_node"
    assert len(critical.density_amplitudes) == 1
    assert critical.density_amplitudes[0] == pytest.approx(
        critical.turning_density_amplitude,
        rel=2e-12,
    )
    assert critical.maximum_pressure == pytest.approx(
        asymptote.isotropic_osmotic_pressure,
        rel=2e-12,
    )


def test_meanfield_crossover_loses_branch_above_threshold():
    asymptote = _reference_asymptote()
    reference = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    supercritical = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=1.01
        * reference.critical_scaled_maier_saupe_strength,
    )

    assert not supercritical.branch_exists
    assert supercritical.density_amplitudes == ()
    assert supercritical.maximum_pressure < asymptote.isotropic_osmotic_pressure
    assert supercritical.status == "meanfield_crossover_no_pressure_root"


def test_fixed_meanfield_persistence_ceiling_inverts_scaled_strength():
    asymptote = _reference_asymptote()
    crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    ceiling = chapter6_wlc_solvent_fixed_meanfield_persistence_ceiling(
        asymptote,
        maier_saupe_strength=0.02,
    )

    assert ceiling == pytest.approx(41.6535662642, rel=2e-10)
    assert 0.02 * ceiling ** (2.0 / 5.0) == pytest.approx(
        crossover.critical_scaled_maier_saupe_strength,
        rel=2e-13,
    )


def test_meanfield_subcritical_branches_have_opposite_compressibility():
    asymptote = _reference_asymptote()
    reference = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.9
        * reference.critical_scaled_maier_saupe_strength,
    )

    lower, upper = crossover.branches
    assert lower.density_amplitude < crossover.turning_density_amplitude
    assert lower.pressure_slope > 0.0
    assert lower.scaled_inverse_compressibility > 0.0
    assert lower.mechanically_stable
    assert lower.status == "meanfield_lower_branch_stable"
    assert upper.density_amplitude > crossover.turning_density_amplitude
    assert upper.pressure_slope < 0.0
    assert upper.scaled_inverse_compressibility < 0.0
    assert not upper.mechanically_stable
    assert upper.status == "meanfield_upper_branch_unstable"


def test_meanfield_saddle_node_is_marginal():
    asymptote = _reference_asymptote()
    reference = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    critical = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=(reference.critical_scaled_maier_saupe_strength),
    )

    (branch,) = critical.branches
    assert branch.pressure_slope == pytest.approx(0.0, abs=2e-13)
    assert branch.scaled_inverse_compressibility == pytest.approx(0.0, abs=2e-14)
    assert not branch.mechanically_stable
    assert branch.status == "meanfield_saddle_node_marginal"


def test_meanfield_zero_strength_branch_recovers_rigid_tail_amplitudes():
    asymptote = _reference_asymptote()
    crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    (branch,) = crossover.branches

    assert branch.localization_amplitude == pytest.approx(
        asymptote.localization_amplitude,
        rel=2e-13,
    )
    assert branch.mean_length_amplitude == pytest.approx(
        asymptote.mean_length_amplitude,
        rel=2e-13,
    )
    assert branch.tail_gap_amplitude == pytest.approx(
        asymptote.tail_gap_amplitude,
        rel=2e-13,
    )
    assert branch.stretched_exponential_amplitude == pytest.approx(
        asymptote.chain_length_stretched_exponential_amplitude,
        rel=2e-13,
    )
    assert branch.monomer_chemical_potential_amplitude == pytest.approx(
        2.0 * asymptote.localization_amplitude,
        rel=2e-13,
    )


def test_meanfield_branch_scaling_closes_tail_and_chemical_potential():
    asymptote = _reference_asymptote()
    reference = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.9
        * reference.critical_scaled_maier_saupe_strength,
    )
    branch = crossover.branches[0]
    scaling = evaluate_chapter6_wlc_solvent_meanfield_branch_scaling(
        asymptote,
        crossover,
        branch_index=0,
        persistence_length=100.0,
    )
    expected_factor = np.exp(
        branch.stretched_exponential_amplitude * 100.0 ** (1.0 / 5.0)
    )

    assert scaling.nematic_mean_length == pytest.approx(
        branch.mean_length_amplitude * 10.0 * expected_factor,
        rel=2e-13,
    )
    assert scaling.tail_gap == pytest.approx(
        branch.tail_gap_amplitude / (10.0 * expected_factor),
        rel=2e-13,
    )
    assert scaling.nematic_mean_length * scaling.tail_gap == pytest.approx(
        1.0,
        rel=2e-13,
    )
    assert scaling.order_parameter_defect == pytest.approx(
        branch.order_defect_amplitude * 100.0 ** (-4.0 / 5.0),
        rel=2e-13,
    )
    assert scaling.physical_monomer_chemical_potential == pytest.approx(
        branch.monomer_chemical_potential_amplitude * 100.0 ** (-1.0 / 5.0)
        - scaling.tail_gap,
        rel=2e-13,
    )
    assert scaling.physical_monomer_chemical_potential > 0.0

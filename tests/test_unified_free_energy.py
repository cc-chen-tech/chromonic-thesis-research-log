import numpy as np


def test_unified_free_energy_reduces_to_chapter6_excluded_volume_for_monomers():
    from chromonic.chapter6_entropy import orientation_averaged_excluded_volume
    from chromonic.odf import axisymmetric_grid, uniform_odf
    from chromonic.unified_free_energy import unified_chromonic_free_energy

    grid = axisymmetric_grid(num_points=64)
    distribution = uniform_odf(grid)
    aggregate_density = 1.3
    cylinder_length = 2.0
    cylinder_diameter = 0.1

    state = unified_chromonic_free_energy(
        grid,
        distribution,
        lengths=np.array([1.0]),
        aggregate_densities=np.array([aggregate_density]),
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=cylinder_length,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=0.0,
        azimuth_points=256,
    )
    expected_excluded = (
        0.5
        * aggregate_density**2
        * orientation_averaged_excluded_volume(
            grid,
            distribution,
            cylinder_length=cylinder_length,
            cylinder_diameter=cylinder_diameter,
            azimuth_points=256,
        )
    )

    assert np.isclose(state.excluded_volume_free_energy_density, expected_excluded)
    assert state.meanfield_free_energy_density == 0.0
    assert np.isclose(
        state.total_free_energy_density,
        state.stacking_free_energy_density
        + state.mixing_free_energy_density
        + state.orientational_entropy_density
        + state.excluded_volume_free_energy_density
        + state.meanfield_free_energy_density,
    )


def test_unified_free_energy_keeps_maier_saupe_attraction_switchable_and_negative():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import unified_chromonic_free_energy

    grid = axisymmetric_grid(num_points=64)
    ordered = boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    aggregate_densities = np.array([0.2, 0.3, 0.1])

    baseline = unified_chromonic_free_energy(
        grid,
        ordered,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )
    attractive = unified_chromonic_free_energy(
        grid,
        ordered,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strength=0.8,
        azimuth_points=192,
    )

    assert attractive.meanfield_free_energy_density < 0.0
    assert np.isclose(
        attractive.total_free_energy_density - baseline.total_free_energy_density,
        attractive.meanfield_free_energy_density,
    )
    assert np.isclose(
        attractive.excluded_volume_free_energy_density,
        baseline.excluded_volume_free_energy_density,
    )


def test_unified_free_energy_maier_saupe_term_vanishes_for_isotropic_odf():
    from chromonic.odf import axisymmetric_grid, uniform_odf
    from chromonic.unified_free_energy import unified_chromonic_free_energy

    grid = axisymmetric_grid(num_points=64)

    state = unified_chromonic_free_energy(
        grid,
        uniform_odf(grid),
        lengths=np.array([1.0, 2.0, 3.0]),
        aggregate_densities=np.array([0.4, 0.2, 0.1]),
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strength=5.0,
        azimuth_points=192,
    )

    assert abs(state.order_parameter) < 1e-14
    assert abs(state.meanfield_free_energy_density) < 1e-14


def test_unified_chemical_potentials_match_fixed_odf_finite_difference():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        unified_chromonic_free_energy,
        unified_chromonic_thermodynamic_state,
    )

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -2.5 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 5.0])
    densities = np.array([0.35, 0.25, 0.12])
    kwargs = dict(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strength=0.7,
        azimuth_points=192,
    )

    thermo = unified_chromonic_thermodynamic_state(
        aggregate_densities=densities,
        **kwargs,
    )
    step = 1e-6
    finite_difference = []
    for index in range(len(lengths)):
        plus = densities.copy()
        minus = densities.copy()
        plus[index] += step
        minus[index] -= step
        f_plus = unified_chromonic_free_energy(
            aggregate_densities=plus,
            **kwargs,
        ).total_free_energy_density
        f_minus = unified_chromonic_free_energy(
            aggregate_densities=minus,
            **kwargs,
        ).total_free_energy_density
        finite_difference.append((f_plus - f_minus) / (2.0 * step))

    assert np.allclose(
        thermo.aggregate_chemical_potentials,
        np.array(finite_difference),
        rtol=2e-7,
        atol=2e-7,
    )


def test_unified_pressure_uses_legendre_transform_and_signed_components():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import unified_chromonic_thermodynamic_state

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    densities = np.array([0.4, 0.2, 0.1])

    thermo = unified_chromonic_thermodynamic_state(
        grid,
        distribution,
        lengths=np.array([1.0, 2.0, 4.0]),
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strength=0.8,
        azimuth_points=192,
    )

    assert np.isclose(
        thermo.osmotic_pressure,
        float(
            np.dot(densities, thermo.aggregate_chemical_potentials)
            - thermo.free_energy.total_free_energy_density
        ),
    )
    assert np.isclose(
        thermo.osmotic_pressure,
        thermo.ideal_mixing_pressure
        + thermo.excluded_volume_pressure
        + thermo.meanfield_pressure,
    )
    assert thermo.ideal_mixing_pressure == np.sum(densities)
    assert thermo.excluded_volume_pressure > 0.0
    assert thermo.meanfield_pressure < 0.0


def test_unified_onsager_maier_saupe_competition_finds_crossover_strength():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        diagnose_unified_onsager_maier_saupe_competition,
    )

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.4, 0.2, 0.1])
    base_kwargs = dict(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        azimuth_points=192,
    )

    neutral = diagnose_unified_onsager_maier_saupe_competition(
        maier_saupe_strength=0.0,
        **base_kwargs,
    )
    below = diagnose_unified_onsager_maier_saupe_competition(
        maier_saupe_strength=0.5 * neutral.critical_maier_saupe_strength,
        **base_kwargs,
    )
    above = diagnose_unified_onsager_maier_saupe_competition(
        maier_saupe_strength=1.5 * neutral.critical_maier_saupe_strength,
        **base_kwargs,
    )

    assert neutral.excluded_length_coefficient > 0.0
    assert neutral.meanfield_length_coefficient == 0.0
    assert neutral.critical_maier_saupe_strength > 0.0
    assert below.net_length_coefficient > 0.0
    assert below.dominant_length_term == "excluded_volume"
    assert below.length_trend == "long_aggregates_penalized"
    assert above.meanfield_length_coefficient < 0.0
    assert above.net_length_coefficient < 0.0
    assert above.dominant_length_term == "maier_saupe"
    assert above.length_trend == "long_aggregates_favored"
    assert np.isclose(
        below.excluded_length_coefficient,
        above.excluded_length_coefficient,
    )


def test_unified_onsager_maier_saupe_length_trend_scan_brackets_crossover():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        scan_unified_onsager_maier_saupe_length_trends,
    )

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.4, 0.2, 0.1])
    scan = scan_unified_onsager_maier_saupe_length_trends(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strengths=(0.0, 0.25, 0.5, 1.0, 2.0),
        azimuth_points=192,
    )

    assert scan.scan_kind == "unified_onsager_maier_saupe_length_trend_scan"
    assert np.allclose(scan.maier_saupe_strengths, (0.0, 0.25, 0.5, 1.0, 2.0))
    assert np.allclose(
        scan.excluded_length_coefficients,
        scan.excluded_length_coefficients[0],
    )
    assert np.all(np.diff(scan.meanfield_length_coefficients) < 0.0)
    assert np.all(np.diff(scan.net_length_coefficients) < 0.0)
    assert scan.trend_labels[0] == "long_aggregates_penalized"
    assert scan.trend_labels[-1] == "long_aggregates_favored"
    assert scan.crossover_bracket[0] < scan.critical_maier_saupe_strength
    assert scan.crossover_bracket[1] > scan.critical_maier_saupe_strength
    assert np.isclose(
        scan.predicted_zero_strength,
        scan.points[0].critical_maier_saupe_strength,
    )
    assert scan.minimum_scanned_strength_favoring_long_aggregates == 0.5
    assert "excluded-volume penalty versus Maier-Saupe attraction" in scan.interpretation


def test_unified_salt_screened_effective_diameter_response_reduces_excluded_penalty():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        diagnose_unified_salt_screened_effective_diameter_response,
    )

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.4, 0.2, 0.1])

    response = diagnose_unified_salt_screened_effective_diameter_response(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        hard_core_diameter=0.08,
        screened_diameter_amplitude=0.04,
        screening_length_nm_values=(9.61, 3.04, 0.961),
        screening_decay_length_nm=2.0,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )

    assert response.screening_model == (
        "D_eff(lambda)=D_hard + D_screen exp(-a/lambda)"
    )
    assert response.salt_trend == "increasing_salt_reduces_excluded_penalty"
    assert response.effective_diameters[0] > response.effective_diameters[-1]
    assert response.effective_diameters[-1] > response.hard_core_diameter
    assert response.excluded_length_coefficients[0] > (
        response.excluded_length_coefficients[-1]
    )
    assert response.excluded_pressures[0] > response.excluded_pressures[-1]
    assert response.all_excluded_responses_positive
    assert response.can_supply_negative_molecular_channel is False
    assert response.points[0].salt_rank == "low_salt_long_debye"
    assert response.points[-1].salt_rank == "high_salt_short_debye"


def test_unified_counterion_molecular_channel_adds_negative_length_slope_without_pressure():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        diagnose_unified_counterion_molecular_channel,
    )

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    coefficient = -0.0921303655465

    channel = diagnose_unified_counterion_molecular_channel(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        counterion_molecular_coefficient=coefficient,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )

    assert channel.channel_form == "f_counterion = k_c sum_l l rho_l"
    assert channel.supplies_negative_molecular_channel
    assert np.isclose(channel.counterion_free_energy_density, coefficient * 1.35)
    assert np.allclose(channel.counterion_chemical_potentials, coefficient * lengths)
    assert abs(channel.counterion_pressure) < 1e-14
    assert np.allclose(
        channel.corrected_chemical_potentials,
        channel.baseline_thermodynamic_state.aggregate_chemical_potentials
        + coefficient * lengths,
    )
    assert np.isclose(
        channel.corrected_osmotic_pressure,
        channel.baseline_thermodynamic_state.osmotic_pressure,
    )
    assert np.isclose(
        channel.reservoir_assignment_pressure_shift,
        -channel.counterion_free_energy_density,
    )
    assert channel.max_abs_chemical_potential_gap_if_reservoir > 0.36
    assert channel.reservoir_assignment_preserves_channel is False


def test_unified_counterion_binding_derived_channel_uses_two_channel_coefficients():
    from chromonic.chapter6_entropy import (
        Chapter6MolecularChannelMechanismLedger,
        diagnose_chapter6_counterion_binding_feasibility,
        diagnose_chapter6_counterion_binding_free_energy_closure,
        diagnose_chapter6_counterion_binding_law_release_calibration,
        diagnose_chapter6_counterion_release_salt_window_sensitivity,
        diagnose_chapter6_counterion_two_channel_binding_closure,
    )
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        diagnose_unified_counterion_binding_derived_channel,
    )

    molecular_ledger = Chapter6MolecularChannelMechanismLedger(
        beta=1.0,
        molecular_response_scale=12.7085876465,
        screened_molecular_coefficient=-0.00786861475766,
        target_molecular_coefficient=-0.0999989803041,
        additional_molecular_coefficient=-0.0921303655465,
        equivalent_stacking_shift=-0.0999989803041,
        screened_stacking_shift=-0.00786861475766,
        additional_stacking_shift=-0.0921303655465,
        fixed_osmotic_offset=0.03,
        osmotic_offset_preserved=True,
    )
    sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        molecular_ledger,
        salt_windows_mM=((1.0, 100.0),),
    )
    feasibility = diagnose_chapter6_counterion_binding_feasibility(
        sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    free_energy = diagnose_chapter6_counterion_binding_free_energy_closure(
        feasibility,
    )
    calibration = diagnose_chapter6_counterion_binding_law_release_calibration(
        free_energy,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
    )
    closure = diagnose_chapter6_counterion_two_channel_binding_closure(calibration)
    point = closure.points[0]

    grid = axisymmetric_grid(num_points=64)
    derived = diagnose_unified_counterion_binding_derived_channel(
        grid=grid,
        distribution=boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes)),
        lengths=np.array([1.0, 2.0, 4.0]),
        aggregate_densities=np.array([0.45, 0.25, 0.1]),
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        binding_point=point,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )

    expected = (
        point.release_entropy_coefficient
        + point.langmuir_site_free_energy_difference
        + point.occupancy_order_bonus_coefficient
        + point.extra_order_bonus_coefficient
    )

    assert derived.source_model == "chapter6_two_channel_counterion_binding"
    assert np.isclose(derived.derived_molecular_coefficient, expected)
    assert np.isclose(
        derived.derived_molecular_coefficient,
        point.predicted_total_counterion_coefficient,
    )
    assert abs(derived.coefficient_residual) < 1e-12
    assert derived.channel.supplies_negative_molecular_channel
    assert abs(derived.channel.counterion_pressure) < 1e-14
    assert np.isclose(
        derived.channel.corrected_osmotic_pressure,
        derived.channel.baseline_thermodynamic_state.osmotic_pressure,
    )
    assert derived.binding_law_is_pressure_neutral


def test_unified_cloud_shadow_osmotic_target_separates_pressure_mechanisms():
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
    from chromonic.unified_free_energy import (
        diagnose_unified_cloud_shadow_osmotic_mechanism_targets,
        diagnose_unified_counterion_molecular_channel,
        diagnose_unified_salt_screened_effective_diameter_response,
    )

    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    target = 0.00122208136345
    salt = diagnose_unified_salt_screened_effective_diameter_response(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        hard_core_diameter=0.08,
        screened_diameter_amplitude=0.04,
        screening_length_nm_values=(9.61, 3.04, 0.961),
        screening_decay_length_nm=2.0,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )
    counterion = diagnose_unified_counterion_molecular_channel(
        grid=grid,
        distribution=distribution,
        lengths=lengths,
        aggregate_densities=densities,
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        counterion_molecular_coefficient=-0.0921303655465,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )

    ledger = diagnose_unified_cloud_shadow_osmotic_mechanism_targets(
        target_osmotic_offset_free_energy_density=target,
        salt_screened_response=salt,
        counterion_molecular_channel=counterion,
    )
    candidates = {candidate.mechanism_name: candidate for candidate in ledger.candidates}

    assert np.isclose(ledger.required_cloud_pressure_shift, -target)
    assert ledger.accepted_pure_offset_mechanism == "reservoir_grand_potential_offset"
    assert ledger.next_mechanism_target == "derive_positive_nematic_cloud_osmotic_offset"
    assert candidates["reservoir_grand_potential_offset"].can_close_target
    assert candidates["reservoir_grand_potential_offset"].changes_length_chemical_potentials is False
    assert abs(candidates["counterion_molecular_channel"].pressure_shift) < 1e-14
    assert not candidates["counterion_molecular_channel"].can_close_target
    assert candidates["counterion_molecular_channel"].status == "pressure_neutral"
    assert candidates["salt_screened_effective_diameter"].pressure_direction_matches
    assert candidates["salt_screened_effective_diameter"].changes_length_chemical_potentials
    assert not candidates["salt_screened_effective_diameter"].can_close_target
    assert candidates["salt_screened_effective_diameter"].status == "pressure_active_but_mu_coupled"


def test_unified_reservoir_activity_model_maps_cloud_offset_to_log_susceptibility():
    from chromonic.unified_free_energy import (
        diagnose_unified_reservoir_activity_osmotic_offset,
    )

    target = 0.00122208136345
    diagnostic = diagnose_unified_reservoir_activity_osmotic_offset(
        target_osmotic_offset_free_energy_density=target,
        low_activity=1.0,
        high_activity=100.0,
        activity_name="salt_mM",
    )

    assert diagnostic.activity_name == "salt_mM"
    assert diagnostic.model_form == "omega_cloud = chi_res log(a/a0)"
    assert np.isclose(diagnostic.log_activity_ratio, np.log(100.0))
    assert np.isclose(
        diagnostic.required_reservoir_susceptibility,
        target / np.log(100.0),
    )
    assert np.isclose(diagnostic.low_activity_offset, 0.0)
    assert np.isclose(diagnostic.high_activity_offset, target)
    assert np.isclose(diagnostic.high_activity_pressure_shift, -target)
    assert diagnostic.changes_length_chemical_potentials is False
    assert diagnostic.can_close_cloud_shadow_pressure_target
    assert diagnostic.susceptibility_sign == "positive_offset_increases_with_activity"
    assert diagnostic.next_derivation_target == (
        "derive_reservoir_susceptibility_from_solvent_counterion_or_crowding"
    )


def test_unified_langmuir_reservoir_solves_binding_multiplier_for_cloud_offset():
    from chromonic.unified_free_energy import (
        diagnose_unified_langmuir_reservoir_osmotic_offset,
    )

    target = 0.00122208136345
    diagnostic = diagnose_unified_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=target,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        activity_name="salt_mM",
    )

    assert diagnostic.model_form == (
        "omega = Gamma log[(1 + K_N a)/(1 + K_I a)]"
    )
    assert diagnostic.activity_name == "salt_mM"
    assert np.isclose(diagnostic.isotropic_binding_constant, 0.01)
    assert diagnostic.required_nematic_binding_multiplier > 1.0
    assert diagnostic.required_nematic_binding_multiplier < 1.01
    assert diagnostic.nematic_binding_constant > diagnostic.isotropic_binding_constant
    assert np.isclose(diagnostic.low_activity_offset, 0.0)
    assert np.isclose(diagnostic.high_activity_offset, target)
    assert np.isclose(diagnostic.high_activity_pressure_shift, -target)
    assert diagnostic.changes_length_chemical_potentials is False
    assert diagnostic.can_close_cloud_shadow_pressure_target
    assert diagnostic.mechanism_sign == "nematic_reservoir_binding_stronger"
    assert diagnostic.next_derivation_target == (
        "derive_phase_dependent_binding_multiplier_from_counterion_solvent_or_crowding"
    )


def test_unified_order_coupled_langmuir_reservoir_maps_multiplier_to_order_gap():
    from chromonic.unified_free_energy import (
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
    )

    diagnostic = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=0.00122208136345,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )

    assert diagnostic.binding_law == "ln K_alpha = ln K0 + epsilon_res S_alpha"
    assert np.isclose(diagnostic.order_parameter_gap, 0.8)
    assert np.isclose(
        diagnostic.required_order_coupling,
        np.log(diagnostic.langmuir.required_nematic_binding_multiplier) / 0.8,
    )
    assert 0.003 < diagnostic.required_order_coupling < 0.004
    assert diagnostic.required_order_coupling_sign == "positive_nematic_binding_coupling"
    assert np.isclose(
        diagnostic.reconstructed_nematic_binding_multiplier,
        diagnostic.langmuir.required_nematic_binding_multiplier,
    )
    assert np.isclose(diagnostic.reconstructed_high_activity_offset, 0.00122208136345)
    assert diagnostic.can_close_cloud_shadow_pressure_target
    assert diagnostic.compatible_with_pressure_only_target
    assert diagnostic.next_derivation_target == (
        "derive_small_positive_order_coupled_reservoir_binding"
    )


def test_unified_order_coupled_langmuir_site_free_energy_derives_reservoir_offset():
    from chromonic.unified_free_energy import (
        derive_unified_order_coupled_langmuir_site_free_energy,
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
    )

    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=0.00122208136345,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    derivation = derive_unified_order_coupled_langmuir_site_free_energy(
        reservoir,
    )

    expected_isotropic_high_occupancy = 1.0 / (1.0 + 1.0 / (0.01 * 100.0))
    expected_nematic_high_occupancy = 1.0 / (
        1.0
        + 1.0
        / (
            0.01
            * np.exp(
                reservoir.required_order_coupling
                * reservoir.nematic_order_parameter
            )
            * 100.0
        )
    )

    assert derivation.source is reservoir
    assert derivation.site_free_energy_form == (
        "x log x + (1 - x) log(1 - x) - x log(K0 a) - epsilon_res S x"
    )
    assert np.allclose(derivation.site_stationarity_residuals, 0.0, atol=1e-12)
    assert np.isclose(
        derivation.isotropic_high_activity_occupancy,
        expected_isotropic_high_occupancy,
    )
    assert np.isclose(
        derivation.nematic_high_activity_occupancy,
        expected_nematic_high_occupancy,
    )
    assert derivation.nematic_high_activity_occupancy > (
        derivation.isotropic_high_activity_occupancy
    )
    assert np.isclose(
        derivation.reconstructed_nematic_binding_multiplier,
        reservoir.reconstructed_nematic_binding_multiplier,
    )
    assert np.isclose(
        derivation.reconstructed_high_activity_offset,
        reservoir.reconstructed_high_activity_offset,
    )
    assert np.isclose(
        derivation.high_activity_pressure_shift,
        -reservoir.reconstructed_high_activity_offset,
    )
    assert derivation.max_abs_stationarity_residual < 1e-12
    assert derivation.max_abs_offset_residual < 1e-12
    assert derivation.changes_length_chemical_potentials is False
    assert derivation.free_energy_minimization_derives_binding_law
    assert derivation.next_derivation_target == (
        "derive_epsilon_res_from_specific_solvent_counterion_or_crowding_microphysics"
    )


def test_unified_crowding_free_volume_derives_required_order_coupling():
    from chromonic.unified_free_energy import (
        derive_unified_crowding_free_volume_order_coupling,
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
    )

    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=0.00122208136345,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    derivation = derive_unified_crowding_free_volume_order_coupling(
        reservoir,
        crowder_osmotic_pressure=0.25,
    )

    assert derivation.source is reservoir
    assert derivation.mechanism_form == (
        "epsilon_res = beta_Pi_crowder * delta_free_volume_per_order"
    )
    assert np.isclose(derivation.crowder_osmotic_pressure, 0.25)
    assert np.isclose(
        derivation.required_free_volume_per_order,
        reservoir.required_order_coupling / 0.25,
    )
    assert np.isclose(
        derivation.required_free_volume_between_phases,
        derivation.required_free_volume_per_order * reservoir.order_parameter_gap,
    )
    assert np.isclose(
        derivation.nematic_minus_isotropic_binding_bonus,
        np.log(reservoir.reconstructed_nematic_binding_multiplier),
    )
    assert np.isclose(
        derivation.reconstructed_order_coupling,
        reservoir.required_order_coupling,
    )
    assert np.isclose(
        derivation.site_free_energy_derivation.reconstructed_high_activity_offset,
        reservoir.reconstructed_high_activity_offset,
    )
    assert derivation.required_free_volume_per_order > 0.0
    assert derivation.required_free_volume_between_phases > 0.0
    assert derivation.sign == "nematic_binding_strengthened_by_free_volume_release"
    assert derivation.changes_length_chemical_potentials is False
    assert derivation.can_reproduce_reservoir_offset
    assert derivation.next_derivation_target == (
        "estimate_crowder_osmotic_pressure_and_site_free_volume_anisotropy"
    )


def test_unified_crowding_free_volume_pressure_window_reports_feasibility():
    from chromonic.unified_free_energy import (
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
        scan_unified_crowding_free_volume_pressure_window,
    )

    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=0.00122208136345,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    scan = scan_unified_crowding_free_volume_pressure_window(
        reservoir,
        crowder_osmotic_pressures=(0.025, 0.1, 0.25, 1.0),
        max_free_volume_between_phases=0.05,
    )

    assert scan.source is reservoir
    assert scan.feasibility_rule == (
        "required_free_volume_between_phases <= max_free_volume_between_phases"
    )
    assert np.allclose(scan.crowder_osmotic_pressures, (0.025, 0.1, 0.25, 1.0))
    assert np.all(np.diff(scan.required_free_volume_between_phases) < 0.0)
    assert np.allclose(
        scan.required_free_volume_between_phases,
        reservoir.required_order_coupling
        * reservoir.order_parameter_gap
        / scan.crowder_osmotic_pressures,
    )
    assert tuple(scan.feasible_flags) == (False, True, True, True)
    assert np.isclose(
        scan.minimum_feasible_crowder_osmotic_pressure,
        0.1,
    )
    assert np.isclose(
        scan.best_margin_point.crowder_osmotic_pressure,
        1.0,
    )
    assert scan.infeasible_low_pressure_count == 1
    assert scan.all_points_reproduce_reservoir_offset
    assert scan.next_derivation_target == (
        "map_crowder_osmotic_pressure_window_to_solvent_or_crowder_concentration"
    )


def test_unified_ideal_crowder_concentration_window_maps_to_pressure_feasibility():
    from chromonic.unified_free_energy import (
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
        scan_unified_ideal_crowder_concentration_window,
    )

    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=0.00122208136345,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    scan = scan_unified_ideal_crowder_concentration_window(
        reservoir,
        crowder_concentrations=(0.01, 0.05, 0.125, 0.5),
        site_volume_scale=2.0,
        max_free_volume_between_phases=0.05,
    )

    assert scan.source is reservoir
    assert scan.concentration_model == "beta_Pi_crowder = c_crowder * v_site"
    assert np.isclose(scan.site_volume_scale, 2.0)
    assert np.allclose(scan.crowder_concentrations, (0.01, 0.05, 0.125, 0.5))
    assert np.allclose(scan.crowder_osmotic_pressures, (0.02, 0.1, 0.25, 1.0))
    assert tuple(scan.feasible_flags) == (False, True, True, True)
    assert np.isclose(scan.minimum_feasible_crowder_concentration, 0.05)
    assert np.isclose(
        scan.minimum_feasible_crowder_osmotic_pressure,
        0.1,
    )
    assert scan.pressure_window is not None
    assert scan.pressure_window.all_points_reproduce_reservoir_offset
    assert scan.next_derivation_target == (
        "calibrate_crowder_concentration_or_site_volume_from_physical_system"
    )


def test_unified_virial_crowder_concentration_window_lowers_threshold():
    from chromonic.unified_free_energy import (
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
        scan_unified_virial_crowder_concentration_window,
    )

    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=0.00122208136345,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    scan = scan_unified_virial_crowder_concentration_window(
        reservoir,
        crowder_concentrations=(0.01, 0.04, 0.05, 0.125),
        site_volume_scale=2.0,
        second_virial_coefficient=20.0,
        max_free_volume_between_phases=0.05,
    )

    assert scan.source is reservoir
    assert scan.concentration_model == "beta_Pi_crowder = c v_site + B2 c^2"
    assert np.isclose(scan.site_volume_scale, 2.0)
    assert np.isclose(scan.second_virial_coefficient, 20.0)
    assert np.allclose(scan.ideal_pressure_component, (0.02, 0.08, 0.1, 0.25))
    assert np.allclose(scan.virial_pressure_component, (0.002, 0.032, 0.05, 0.3125))
    assert np.allclose(scan.crowder_osmotic_pressures, (0.022, 0.112, 0.15, 0.5625))
    assert tuple(scan.feasible_flags) == (False, True, True, True)
    assert np.isclose(scan.minimum_feasible_crowder_concentration, 0.04)
    assert scan.minimum_feasible_crowder_concentration < 0.05
    assert scan.pressure_window.all_points_reproduce_reservoir_offset
    assert scan.next_derivation_target == (
        "calibrate_second_virial_crowder_eos_against_solvent_or_polymer_data"
    )

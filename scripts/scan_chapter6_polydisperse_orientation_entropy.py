"""Scan the Chapter 6 polydisperse arbitrary-orientation entropy ledger."""

import numpy as np

from chromonic.chapter5_residual import Chapter5ScreenedFreeEnergyModel
from chromonic.chapter6_entropy import (
    diagnose_chapter6_counterion_binding_feasibility,
    diagnose_chapter6_counterion_binding_free_energy_closure,
    diagnose_chapter6_counterion_binding_law_closure,
    diagnose_chapter6_counterion_binding_law_release_calibration,
    diagnose_chapter6_counterion_order_coupled_binding_closure,
    diagnose_chapter6_counterion_release_target,
    diagnose_chapter6_counterion_release_salt_window_sensitivity,
    diagnose_chapter6_counterion_two_channel_binding_closure,
    diagnose_chapter6_counterion_two_channel_thermodynamic_ledger,
    diagnose_chapter6_molecular_channel_mechanism_candidate,
    diagnose_chapter6_molecular_channel_mechanism_ledger,
    diagnose_length_dependent_cylinder_molecular_osmotic_grid_refinement,
    diagnose_length_dependent_cylinder_molecular_channel_scale_to_target,
    diagnose_length_dependent_cylinder_screened_free_energy_amplitude_gap,
    diagnose_length_dependent_cylinder_screened_free_energy_scale_to_target,
    length_dependent_cylinder_phase_residual,
    length_dependent_cylinder_mixing_entropy_state,
    length_dependent_cylinder_natural_iteration_step,
    length_dependent_cylinder_thermodynamic_state,
    length_dependent_cylinder_variational_derivative,
    polydisperse_cylinder_mixing_entropy_state,
    solve_length_dependent_cylinder_cloud_shadow_root,
    solve_length_dependent_cylinder_odf,
    solve_length_dependent_cylinder_screened_free_energy_cloud_shadow_root,
)
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2, uniform_odf


def main() -> None:
    grid_points = 64
    azimuth_points = 256
    lengths = np.array([1.0, 2.0, 4.0], dtype=float)
    number_densities = np.array([0.45, 0.25, 0.1], dtype=float)
    candidate_nematic_densities = np.array([0.32, 0.22, 0.14], dtype=float)
    cylinder_diameter = 0.1
    maier_saupe_strength = 4.0
    meanfield_grid_points = 32
    meanfield_azimuth_points = 128
    parsons_lee_packing_length_scale = 0.2
    parsons_lee_grid_points = 24
    parsons_lee_azimuth_points = 96
    nematic_molecular_excess_coefficient = -0.10
    nematic_osmotic_offset = 0.03
    screened_debye_length_nm = 9.61
    screened_model = Chapter5ScreenedFreeEnergyModel(
        short_decay_length_nm=1.37369573512,
        long_decay_length_nm=10.7241363203,
        molecular_baseline=0.00419916406282,
        molecular_short_amplitude=-0.0112900762695,
        molecular_long_amplitude=-0.00696414537084,
        osmotic_baseline=0.00853602053886,
        osmotic_short_amplitude=0.000526289741419,
        osmotic_long_amplitude=0.000324635385886,
    )

    grid = axisymmetric_grid(num_points=grid_points)
    meanfield_grid = axisymmetric_grid(num_points=meanfield_grid_points)
    parsons_lee_grid = axisymmetric_grid(num_points=parsons_lee_grid_points)
    cases = (
        ("isotropic", uniform_odf(grid)),
        ("ordered", boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))),
    )

    print("chapter6_polydisperse_orientation_entropy")
    print(f"grid_points={grid_points}")
    print(f"azimuth_points={azimuth_points}")
    print("lengths=" + ",".join(f"{value:.12g}" for value in lengths))
    print(
        "number_densities="
        + ",".join(f"{value:.12g}" for value in number_densities)
    )
    print(f"cylinder_diameter={cylinder_diameter:.12g}")
    print()
    print(
        "case\ttotal_number_density\tmolecular_length_density\t"
        "angular_excluded_volume_average\tlength_mixing\torientational_entropy\t"
        "excluded_volume\ttotal"
    )
    for name, distribution in cases:
        state = polydisperse_cylinder_mixing_entropy_state(
            grid,
            distribution,
            lengths=lengths,
            number_densities=number_densities,
            cylinder_diameter=cylinder_diameter,
            azimuth_points=azimuth_points,
        )
        print(
            f"{name}\t"
            f"{state.total_number_density:.12g}\t"
            f"{state.molecular_length_density:.12g}\t"
            f"{state.angular_excluded_volume_average:.12g}\t"
            f"{state.length_mixing_free_energy_density:.12g}\t"
            f"{state.orientational_entropy_density:.12g}\t"
            f"{state.excluded_volume_free_energy_density:.12g}\t"
            f"{state.total_free_energy_density:.12g}"
        )

    length_dependent_distributions = np.vstack(
        [
            boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
            boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
        ]
    )
    length_dependent = length_dependent_cylinder_mixing_entropy_state(
        grid,
        length_dependent_distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        azimuth_points=azimuth_points,
    )
    derivative = length_dependent_cylinder_variational_derivative(
        grid,
        length_dependent_distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        azimuth_points=azimuth_points,
    )
    updated = length_dependent_cylinder_natural_iteration_step(
        grid,
        length_dependent_distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        damping=0.25,
        azimuth_points=azimuth_points,
    )
    updated_state = length_dependent_cylinder_mixing_entropy_state(
        grid,
        updated,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        azimuth_points=azimuth_points,
    )
    updated_derivative = length_dependent_cylinder_variational_derivative(
        grid,
        updated,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        azimuth_points=azimuth_points,
    )
    iteration_result = solve_length_dependent_cylinder_odf(
        grid,
        length_dependent_distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=azimuth_points,
    )
    isotropic_result = solve_length_dependent_cylinder_odf(
        grid,
        np.vstack([uniform_odf(grid) for _ in lengths]),
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=azimuth_points,
    )
    candidate_nematic_result = solve_length_dependent_cylinder_odf(
        grid,
        length_dependent_distributions,
        lengths=lengths,
        number_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=azimuth_points,
    )
    isotropic_thermo = length_dependent_cylinder_thermodynamic_state(
        grid,
        isotropic_result.distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        azimuth_points=azimuth_points,
    )
    candidate_nematic_thermo = length_dependent_cylinder_thermodynamic_state(
        grid,
        candidate_nematic_result.distributions,
        lengths=lengths,
        number_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        azimuth_points=azimuth_points,
    )
    phase_residual = length_dependent_cylinder_phase_residual(
        isotropic_thermo,
        candidate_nematic_thermo,
    )
    cloud_shadow_root = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=number_densities / np.sum(number_densities),
        initial_cloud_total_density=float(np.sum(number_densities)),
        initial_shadow_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        isotropic_initial_distributions=np.vstack([uniform_odf(grid) for _ in lengths]),
        nematic_initial_distributions=length_dependent_distributions,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=400,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=azimuth_points,
    )
    meanfield_root = solve_length_dependent_cylinder_cloud_shadow_root(
        meanfield_grid,
        lengths=lengths,
        parent_number_fractions=number_densities / np.sum(number_densities),
        initial_cloud_total_density=float(np.sum(number_densities)),
        initial_shadow_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        isotropic_initial_distributions=np.vstack(
            [uniform_odf(meanfield_grid) for _ in lengths]
        ),
        nematic_initial_distributions=np.vstack(
            [
                boltzmann_odf(meanfield_grid, -0.5 * legendre_p2(meanfield_grid.nodes)),
                boltzmann_odf(meanfield_grid, -2.0 * legendre_p2(meanfield_grid.nodes)),
                boltzmann_odf(meanfield_grid, -5.0 * legendre_p2(meanfield_grid.nodes)),
            ]
        ),
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=400,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=meanfield_azimuth_points,
    )
    parsons_lee_root = solve_length_dependent_cylinder_cloud_shadow_root(
        parsons_lee_grid,
        lengths=lengths,
        parent_number_fractions=number_densities / np.sum(number_densities),
        initial_cloud_total_density=float(np.sum(number_densities)),
        initial_shadow_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        isotropic_initial_distributions=np.vstack(
            [uniform_odf(parsons_lee_grid) for _ in lengths]
        ),
        nematic_initial_distributions=np.vstack(
            [
                boltzmann_odf(parsons_lee_grid, -0.5 * legendre_p2(parsons_lee_grid.nodes)),
                boltzmann_odf(parsons_lee_grid, -2.0 * legendre_p2(parsons_lee_grid.nodes)),
                boltzmann_odf(parsons_lee_grid, -5.0 * legendre_p2(parsons_lee_grid.nodes)),
            ]
        ),
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=parsons_lee_azimuth_points,
    )
    molecular_osmotic_root = solve_length_dependent_cylinder_cloud_shadow_root(
        parsons_lee_grid,
        lengths=lengths,
        parent_number_fractions=number_densities / np.sum(number_densities),
        initial_cloud_total_density=float(np.sum(number_densities)),
        initial_shadow_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        nematic_molecular_excess_coefficient=nematic_molecular_excess_coefficient,
        nematic_osmotic_offset_free_energy_density=nematic_osmotic_offset,
        isotropic_initial_distributions=np.vstack(
            [uniform_odf(parsons_lee_grid) for _ in lengths]
        ),
        nematic_initial_distributions=np.vstack(
            [
                boltzmann_odf(parsons_lee_grid, -0.5 * legendre_p2(parsons_lee_grid.nodes)),
                boltzmann_odf(parsons_lee_grid, -2.0 * legendre_p2(parsons_lee_grid.nodes)),
                boltzmann_odf(parsons_lee_grid, -5.0 * legendre_p2(parsons_lee_grid.nodes)),
            ]
        ),
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=parsons_lee_azimuth_points,
    )
    molecular_osmotic_refinement = (
        diagnose_length_dependent_cylinder_molecular_osmotic_grid_refinement(
            lengths=lengths,
            parent_number_densities=number_densities,
            initial_shadow_densities=candidate_nematic_densities,
            cylinder_diameter=cylinder_diameter,
            nematic_molecular_excess_coefficient=nematic_molecular_excess_coefficient,
            nematic_osmotic_offset_free_energy_density=nematic_osmotic_offset,
            candidate_grid_points=parsons_lee_grid_points,
            candidate_azimuth_points=parsons_lee_azimuth_points,
            reference_grid_points=32,
            reference_azimuth_points=128,
            odf_damping=0.25,
            odf_tolerance=1e-8,
            odf_max_iterations=300,
            root_tolerance=1e-8,
            root_max_iterations=32,
        )
    )
    screened_root = solve_length_dependent_cylinder_screened_free_energy_cloud_shadow_root(
        parsons_lee_grid,
        lengths=lengths,
        parent_number_densities=number_densities,
        initial_shadow_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        screened_free_energy_model=screened_model,
        debye_length_nm=screened_debye_length_nm,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=parsons_lee_azimuth_points,
    )
    amplitude_gap = diagnose_length_dependent_cylinder_screened_free_energy_amplitude_gap(
        parsons_lee_grid,
        lengths=lengths,
        parent_number_densities=number_densities,
        initial_shadow_densities=candidate_nematic_densities,
        cylinder_diameter=cylinder_diameter,
        screened_free_energy_model=screened_model,
        debye_length_nm=screened_debye_length_nm,
        target_nematic_molecular_excess_coefficient=(
            nematic_molecular_excess_coefficient
        ),
        target_nematic_osmotic_offset_free_energy_density=nematic_osmotic_offset,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=300,
        root_tolerance=1e-8,
        root_max_iterations=32,
        azimuth_points=parsons_lee_azimuth_points,
    )
    scale_calibration = (
        diagnose_length_dependent_cylinder_screened_free_energy_scale_to_target(
            parsons_lee_grid,
            lengths=lengths,
            parent_number_densities=number_densities,
            initial_shadow_densities=candidate_nematic_densities,
            cylinder_diameter=cylinder_diameter,
            screened_free_energy_model=screened_model,
            debye_length_nm=screened_debye_length_nm,
            target_nematic_molecular_excess_coefficient=(
                nematic_molecular_excess_coefficient
            ),
            target_nematic_osmotic_offset_free_energy_density=nematic_osmotic_offset,
            lower_scale=1.0,
            upper_scale=32.0,
            scale_tolerance=1e-3,
            max_scale_iterations=16,
            odf_damping=0.25,
            odf_tolerance=1e-8,
            odf_max_iterations=300,
            root_tolerance=1e-8,
            root_max_iterations=32,
            azimuth_points=parsons_lee_azimuth_points,
        )
    )
    molecular_channel_calibration = (
        diagnose_length_dependent_cylinder_molecular_channel_scale_to_target(
            parsons_lee_grid,
            lengths=lengths,
            parent_number_densities=number_densities,
            initial_shadow_densities=candidate_nematic_densities,
            cylinder_diameter=cylinder_diameter,
            screened_free_energy_model=screened_model,
            debye_length_nm=screened_debye_length_nm,
            target_nematic_molecular_excess_coefficient=(
                nematic_molecular_excess_coefficient
            ),
            fixed_nematic_osmotic_offset_free_energy_density=nematic_osmotic_offset,
            lower_scale=1.0,
            upper_scale=20.0,
            scale_tolerance=1e-3,
            max_scale_iterations=16,
            odf_damping=0.25,
            odf_tolerance=1e-8,
            odf_max_iterations=300,
            root_tolerance=1e-8,
            root_max_iterations=32,
            azimuth_points=parsons_lee_azimuth_points,
        )
    )
    accepted_molecular_candidate = diagnose_chapter6_molecular_channel_mechanism_candidate(
        molecular_channel_calibration,
        candidate_name="molecular_only_effective_diameter",
        candidate_molecular_response_scale=(
            molecular_channel_calibration.molecular_response_scale
        ),
        candidate_osmotic_offset_amplification=1.0,
        max_molecular_relative_error=0.02,
        max_osmotic_amplification_error=0.05,
    )
    uniform_multiplier_candidate = diagnose_chapter6_molecular_channel_mechanism_candidate(
        molecular_channel_calibration,
        candidate_name="uniform_screened_multiplier",
        candidate_molecular_response_scale=scale_calibration.response_scale,
        candidate_osmotic_offset_amplification=(
            scale_calibration.scaled_nematic_osmotic_offset_free_energy_density
            / molecular_channel_calibration.fixed_nematic_osmotic_offset_free_energy_density
        ),
        max_molecular_relative_error=0.02,
        max_osmotic_amplification_error=0.05,
    )
    molecular_channel_ledger = diagnose_chapter6_molecular_channel_mechanism_ledger(
        molecular_channel_calibration,
        beta=1.0,
    )
    counterion_release = diagnose_chapter6_counterion_release_target(
        molecular_channel_ledger,
        salt_mM=1.0,
        reference_salt_mM=100.0,
    )
    counterion_sensitivity = diagnose_chapter6_counterion_release_salt_window_sensitivity(
        molecular_channel_ledger,
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
    )
    counterion_binding_feasibility = diagnose_chapter6_counterion_binding_feasibility(
        counterion_sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
    )
    counterion_binding_free_energy = (
        diagnose_chapter6_counterion_binding_free_energy_closure(
            counterion_binding_feasibility
        )
    )
    counterion_order_coupled_binding = (
        diagnose_chapter6_counterion_order_coupled_binding_closure(
            counterion_binding_free_energy,
            isotropic_order_parameter=0.0,
            nematic_order_parameter=0.8,
            coefficient_tolerance=1e-3,
        )
    )
    counterion_binding_law = diagnose_chapter6_counterion_binding_law_closure(
        counterion_sensitivity,
        charged_sites_per_monomer=2.0,
        isotropic_bound_fraction=0.25,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        order_coupling=counterion_order_coupled_binding.candidate_order_coupling,
        coefficient_tolerance=1e-3,
    )
    counterion_binding_law_release_calibration = (
        diagnose_chapter6_counterion_binding_law_release_calibration(
            counterion_binding_free_energy,
            isotropic_order_parameter=0.0,
            nematic_order_parameter=0.8,
        )
    )
    counterion_two_channel_binding = (
        diagnose_chapter6_counterion_two_channel_binding_closure(
            counterion_binding_law_release_calibration
        )
    )
    counterion_two_channel_thermodynamics = (
        diagnose_chapter6_counterion_two_channel_thermodynamic_ledger(
            counterion_two_channel_binding.points[1],
            lengths=lengths,
            number_densities=number_densities,
        )
    )
    print()
    print("length_dependent_odf")
    print(
        "total_number_density\tmolecular_length_density\tlength_mixing\t"
        "orientational_entropy\texcluded_volume\ttotal"
    )
    print(
        f"{length_dependent.total_number_density:.12g}\t"
        f"{length_dependent.molecular_length_density:.12g}\t"
        f"{length_dependent.length_mixing_free_energy_density:.12g}\t"
        f"{length_dependent.orientational_entropy_density:.12g}\t"
        f"{length_dependent.excluded_volume_free_energy_density:.12g}\t"
        f"{length_dependent.total_free_energy_density:.12g}"
    )
    print("pair_angular_excluded_volume_average")
    for row in length_dependent.pair_angular_excluded_volume_average:
        print("\t".join(f"{value:.12g}" for value in row))
    print()
    print("variational_derivative")
    print(f"max_stationarity_residual={derivative.max_stationarity_residual:.12g}")
    print("gauge_constants=" + ",".join(f"{value:.12g}" for value in derivative.gauge_constants))
    print(
        "excluded_field_ranges="
        + ";".join(
            f"{np.min(row):.12g},{np.max(row):.12g}"
            for row in derivative.excluded_fields
        )
    )
    print()
    print("natural_iteration_step")
    print(f"damping=0.25")
    print(f"before_total={length_dependent.total_free_energy_density:.12g}")
    print(f"after_total={updated_state.total_free_energy_density:.12g}")
    print(f"before_max_stationarity_residual={derivative.max_stationarity_residual:.12g}")
    print(f"after_max_stationarity_residual={updated_derivative.max_stationarity_residual:.12g}")
    print()
    print("converged_natural_iteration")
    print("damping=0.25")
    print(f"tolerance=1e-08")
    print(f"converged={iteration_result.converged}")
    print(f"iterations={iteration_result.iterations}")
    print(f"final_total={iteration_result.free_energy_history[-1]:.12g}")
    print(
        "final_max_stationarity_residual="
        f"{iteration_result.stationarity_residual_history[-1]:.12g}"
    )
    print(f"final_step_residual={iteration_result.step_residual_history[-1]:.12g}")
    print()
    print("candidate_two_phase_residual")
    print(
        "candidate_nematic_densities="
        + ",".join(f"{value:.12g}" for value in candidate_nematic_densities)
    )
    print(f"isotropic_converged={isotropic_result.converged}")
    print(f"candidate_nematic_converged={candidate_nematic_result.converged}")
    print(f"isotropic_pressure={isotropic_thermo.osmotic_pressure:.12g}")
    print(f"candidate_nematic_pressure={candidate_nematic_thermo.osmotic_pressure:.12g}")
    print(f"pressure_residual={phase_residual.pressure_residual:.12g}")
    print(
        "chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}" for value in phase_residual.chemical_potential_residuals
        )
    )
    print(
        "max_chemical_potential_residual="
        f"{phase_residual.max_chemical_potential_residual:.12g}"
    )
    print(f"isotropic_mean_length={phase_residual.isotropic_mean_length:.12g}")
    print(f"candidate_nematic_mean_length={phase_residual.nematic_mean_length:.12g}")
    print(f"fractionation_ratio={phase_residual.fractionation_ratio:.12g}")
    print()
    print("cloud_shadow_root")
    print(f"converged={cloud_shadow_root.converged}")
    print(f"iterations={cloud_shadow_root.iterations}")
    print(f"max_abs_residual={cloud_shadow_root.max_abs_residual:.12g}")
    print(
        "isotropic_cloud_densities="
        + ",".join(
            f"{value:.12g}" for value in cloud_shadow_root.isotropic_cloud_densities
        )
    )
    print(
        "nematic_shadow_densities="
        + ",".join(
            f"{value:.12g}" for value in cloud_shadow_root.nematic_shadow_densities
        )
    )
    print(f"pressure_residual={cloud_shadow_root.residual.pressure_residual:.12g}")
    print(
        "chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in cloud_shadow_root.residual.chemical_potential_residuals
        )
    )
    print(f"isotropic_mean_length={cloud_shadow_root.residual.isotropic_mean_length:.12g}")
    print(f"shadow_mean_length={cloud_shadow_root.residual.nematic_mean_length:.12g}")
    print(f"fractionation_ratio={cloud_shadow_root.residual.fractionation_ratio:.12g}")
    print()
    print("maier_saupe_cloud_shadow_root")
    print(f"maier_saupe_strength={maier_saupe_strength:.12g}")
    print(f"grid_points={meanfield_grid_points}")
    print(f"azimuth_points={meanfield_azimuth_points}")
    print(f"converged={meanfield_root.converged}")
    print(f"iterations={meanfield_root.iterations}")
    print(f"max_abs_residual={meanfield_root.max_abs_residual:.12g}")
    print(
        "isotropic_cloud_densities="
        + ",".join(
            f"{value:.12g}" for value in meanfield_root.isotropic_cloud_densities
        )
    )
    print(
        "nematic_shadow_densities="
        + ",".join(
            f"{value:.12g}" for value in meanfield_root.nematic_shadow_densities
        )
    )
    print(f"pressure_residual={meanfield_root.residual.pressure_residual:.12g}")
    print(
        "chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in meanfield_root.residual.chemical_potential_residuals
        )
    )
    print(
        "isotropic_meanfield_order_density="
        f"{meanfield_root.isotropic.free_energy.meanfield_order_density:.12g}"
    )
    print(
        "shadow_meanfield_order_density="
        f"{meanfield_root.nematic.free_energy.meanfield_order_density:.12g}"
    )
    print(f"isotropic_mean_length={meanfield_root.residual.isotropic_mean_length:.12g}")
    print(f"shadow_mean_length={meanfield_root.residual.nematic_mean_length:.12g}")
    print(f"fractionation_ratio={meanfield_root.residual.fractionation_ratio:.12g}")
    print()
    print("parsons_lee_cloud_shadow_root")
    print(f"packing_length_scale={parsons_lee_packing_length_scale:.12g}")
    print(f"grid_points={parsons_lee_grid_points}")
    print(f"azimuth_points={parsons_lee_azimuth_points}")
    print(f"converged={parsons_lee_root.converged}")
    print(f"iterations={parsons_lee_root.iterations}")
    print(f"max_abs_residual={parsons_lee_root.max_abs_residual:.12g}")
    print(
        "isotropic_cloud_densities="
        + ",".join(
            f"{value:.12g}" for value in parsons_lee_root.isotropic_cloud_densities
        )
    )
    print(
        "nematic_shadow_densities="
        + ",".join(
            f"{value:.12g}" for value in parsons_lee_root.nematic_shadow_densities
        )
    )
    print(f"pressure_residual={parsons_lee_root.residual.pressure_residual:.12g}")
    print(
        "chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in parsons_lee_root.residual.chemical_potential_residuals
        )
    )
    print(
        "isotropic_packing_fraction="
        f"{parsons_lee_root.isotropic.free_energy.parsons_lee_packing_fraction:.12g}"
    )
    print(
        "shadow_packing_fraction="
        f"{parsons_lee_root.nematic.free_energy.parsons_lee_packing_fraction:.12g}"
    )
    print(f"isotropic_mean_length={parsons_lee_root.residual.isotropic_mean_length:.12g}")
    print(f"shadow_mean_length={parsons_lee_root.residual.nematic_mean_length:.12g}")
    print(f"fractionation_ratio={parsons_lee_root.residual.fractionation_ratio:.12g}")
    print()
    print("phase_dependent_molecular_osmotic_root")
    print(f"nematic_molecular_excess_coefficient={nematic_molecular_excess_coefficient:.12g}")
    print(f"nematic_osmotic_offset_free_energy_density={nematic_osmotic_offset:.12g}")
    print(f"grid_points={parsons_lee_grid_points}")
    print(f"azimuth_points={parsons_lee_azimuth_points}")
    print(f"converged={molecular_osmotic_root.converged}")
    print(f"iterations={molecular_osmotic_root.iterations}")
    print(f"max_abs_residual={molecular_osmotic_root.max_abs_residual:.12g}")
    print(
        "isotropic_cloud_densities="
        + ",".join(
            f"{value:.12g}" for value in molecular_osmotic_root.isotropic_cloud_densities
        )
    )
    print(
        "nematic_shadow_densities="
        + ",".join(
            f"{value:.12g}" for value in molecular_osmotic_root.nematic_shadow_densities
        )
    )
    print(f"pressure_residual={molecular_osmotic_root.residual.pressure_residual:.12g}")
    print(
        "chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in molecular_osmotic_root.residual.chemical_potential_residuals
        )
    )
    print(
        "nematic_molecular_excess_free_energy="
        f"{molecular_osmotic_root.nematic.free_energy.molecular_excess_free_energy_density:.12g}"
    )
    print(
        "nematic_osmotic_offset_pressure="
        f"{molecular_osmotic_root.nematic.osmotic_offset_pressure:.12g}"
    )
    print(f"isotropic_mean_length={molecular_osmotic_root.residual.isotropic_mean_length:.12g}")
    print(f"shadow_mean_length={molecular_osmotic_root.residual.nematic_mean_length:.12g}")
    print(f"fractionation_ratio={molecular_osmotic_root.residual.fractionation_ratio:.12g}")
    print()
    print("phase_dependent_molecular_osmotic_grid_refinement")
    print(
        "candidate_grid="
        f"{molecular_osmotic_refinement.candidate.grid_points},"
        f"{molecular_osmotic_refinement.candidate.azimuth_points}"
    )
    print(
        "reference_grid="
        f"{molecular_osmotic_refinement.reference.grid_points},"
        f"{molecular_osmotic_refinement.reference.azimuth_points}"
    )
    print(f"max_residual={molecular_osmotic_refinement.max_residual:.12g}")
    print(
        "candidate_fractionation_ratio="
        f"{molecular_osmotic_refinement.candidate.root.residual.fractionation_ratio:.12g}"
    )
    print(
        "reference_fractionation_ratio="
        f"{molecular_osmotic_refinement.reference.root.residual.fractionation_ratio:.12g}"
    )
    print(
        "fractionation_ratio_error="
        f"{molecular_osmotic_refinement.fractionation_ratio_error:.12g}"
    )
    print(
        "max_cloud_density_error="
        f"{molecular_osmotic_refinement.max_cloud_density_error:.12g}"
    )
    print(
        "max_shadow_density_error="
        f"{molecular_osmotic_refinement.max_shadow_density_error:.12g}"
    )
    print()
    print("screened_free_energy_chapter6_root")
    print(f"debye_length_nm={screened_root.debye_length_nm:.12g}")
    print(
        "predicted_k_N="
        f"{screened_root.prediction.nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "predicted_omega_N="
        f"{screened_root.prediction.nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "short_screened_basis="
        f"{screened_root.prediction.short_screened_basis:.12g}"
    )
    print(
        "long_screened_basis="
        f"{screened_root.prediction.long_screened_basis:.12g}"
    )
    print(f"converged={screened_root.root.converged}")
    print(f"iterations={screened_root.root.iterations}")
    print(f"max_abs_residual={screened_root.root.max_abs_residual:.12g}")
    print(
        "isotropic_cloud_densities="
        + ",".join(
            f"{value:.12g}" for value in screened_root.root.isotropic_cloud_densities
        )
    )
    print(
        "nematic_shadow_densities="
        + ",".join(
            f"{value:.12g}" for value in screened_root.root.nematic_shadow_densities
        )
    )
    print(f"pressure_residual={screened_root.root.residual.pressure_residual:.12g}")
    print(
        "chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in screened_root.root.residual.chemical_potential_residuals
        )
    )
    print(
        "isotropic_mean_length="
        f"{screened_root.root.residual.isotropic_mean_length:.12g}"
    )
    print(
        "shadow_mean_length="
        f"{screened_root.root.residual.nematic_mean_length:.12g}"
    )
    print(
        "fractionation_ratio="
        f"{screened_root.root.residual.fractionation_ratio:.12g}"
    )
    print()
    print("screened_free_energy_amplitude_gap")
    print(f"debye_length_nm={amplitude_gap.screened.debye_length_nm:.12g}")
    print(
        "screened_k_N="
        f"{amplitude_gap.screened.prediction.nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "target_k_N="
        f"{amplitude_gap.target_nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "molecular_coefficient_amplification="
        f"{amplitude_gap.molecular_coefficient_amplification:.12g}"
    )
    print(
        "screened_omega_N="
        f"{amplitude_gap.screened.prediction.nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "target_omega_N="
        f"{amplitude_gap.target_nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "osmotic_offset_amplification="
        f"{amplitude_gap.osmotic_offset_amplification:.12g}"
    )
    print(
        "screened_fractionation_signal="
        f"{amplitude_gap.screened_fractionation_signal:.12g}"
    )
    print(
        "target_fractionation_signal="
        f"{amplitude_gap.target_fractionation_signal:.12g}"
    )
    print(
        "fractionation_signal_amplification="
        f"{amplitude_gap.fractionation_signal_amplification:.12g}"
    )
    print(f"max_abs_residual={amplitude_gap.max_abs_residual:.12g}")
    print()
    print("screened_free_energy_scale_to_target")
    print(f"response_scale={scale_calibration.response_scale:.12g}")
    print(
        "scaled_k_N="
        f"{scale_calibration.scaled_nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "scaled_omega_N="
        f"{scale_calibration.scaled_nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "target_fractionation_ratio="
        f"{scale_calibration.target_fractionation_ratio:.12g}"
    )
    print(
        "scaled_fractionation_ratio="
        f"{scale_calibration.scaled_fractionation_ratio:.12g}"
    )
    print(
        "fractionation_ratio_error="
        f"{scale_calibration.fractionation_ratio_error:.12g}"
    )
    print(f"iterations={scale_calibration.iterations}")
    print(f"max_abs_residual={scale_calibration.max_abs_residual:.12g}")
    print()
    print("molecular_channel_scale_to_target")
    print(
        "molecular_response_scale="
        f"{molecular_channel_calibration.molecular_response_scale:.12g}"
    )
    print(
        "scaled_k_N="
        f"{molecular_channel_calibration.scaled_nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "fixed_omega_N="
        f"{molecular_channel_calibration.fixed_nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "osmotic_offset_amplification_against_target="
        f"{molecular_channel_calibration.osmotic_offset_amplification_against_target:.12g}"
    )
    print(
        "target_fractionation_ratio="
        f"{molecular_channel_calibration.target_fractionation_ratio:.12g}"
    )
    print(
        "scaled_fractionation_ratio="
        f"{molecular_channel_calibration.scaled_fractionation_ratio:.12g}"
    )
    print(
        "fractionation_ratio_error="
        f"{molecular_channel_calibration.fractionation_ratio_error:.12g}"
    )
    print(f"iterations={molecular_channel_calibration.iterations}")
    print(f"max_abs_residual={molecular_channel_calibration.max_abs_residual:.12g}")
    print()
    print("molecular_channel_mechanism_candidate_score")
    print(
        "candidate\tpasses\tmolecular_scale\tmolecular_relative_error\t"
        "osmotic_amplification\tosmotic_amplification_error"
    )
    for candidate in (accepted_molecular_candidate, uniform_multiplier_candidate):
        print(
            f"{candidate.candidate_name}\t"
            f"{candidate.passes}\t"
            f"{candidate.candidate_molecular_response_scale:.12g}\t"
            f"{candidate.molecular_relative_error:.12g}\t"
            f"{candidate.candidate_osmotic_offset_amplification:.12g}\t"
            f"{candidate.osmotic_amplification_error:.12g}"
        )
    print()
    print("molecular_channel_mechanism_ledger")
    print(f"beta={molecular_channel_ledger.beta:.12g}")
    print(
        "screened_molecular_coefficient="
        f"{molecular_channel_ledger.screened_molecular_coefficient:.12g}"
    )
    print(
        "target_molecular_coefficient="
        f"{molecular_channel_ledger.target_molecular_coefficient:.12g}"
    )
    print(
        "additional_molecular_coefficient="
        f"{molecular_channel_ledger.additional_molecular_coefficient:.12g}"
    )
    print(
        "screened_stacking_shift="
        f"{molecular_channel_ledger.screened_stacking_shift:.12g}"
    )
    print(
        "equivalent_stacking_shift="
        f"{molecular_channel_ledger.equivalent_stacking_shift:.12g}"
    )
    print(
        "additional_stacking_shift="
        f"{molecular_channel_ledger.additional_stacking_shift:.12g}"
    )
    print(f"fixed_osmotic_offset={molecular_channel_ledger.fixed_osmotic_offset:.12g}")
    print(f"osmotic_offset_preserved={molecular_channel_ledger.osmotic_offset_preserved}")
    print()
    print("counterion_release_target")
    print(f"salt_mM={counterion_release.salt_mM:.12g}")
    print(f"reference_salt_mM={counterion_release.reference_salt_mM:.12g}")
    print(f"log_salt_ratio={counterion_release.log_salt_ratio:.12g}")
    print(
        "released_counterions_per_monomer="
        f"{counterion_release.released_counterions_per_monomer:.12g}"
    )
    print(
        "target_additional_molecular_coefficient="
        f"{counterion_release.target_additional_molecular_coefficient:.12g}"
    )
    print(
        "predicted_additional_molecular_coefficient="
        f"{counterion_release.predicted_additional_molecular_coefficient:.12g}"
    )
    print(f"residual={counterion_release.residual:.12g}")
    print(f"osmotic_offset_preserved={counterion_release.osmotic_offset_preserved}")
    print()
    print("counterion_release_salt_window_sensitivity")
    print("salt_mM\treference_salt_mM\tlog_salt_ratio\treleased_counterions_per_monomer")
    for point in counterion_sensitivity.points:
        print(
            f"{point.salt_mM:.12g}\t"
            f"{point.reference_salt_mM:.12g}\t"
            f"{point.log_salt_ratio:.12g}\t"
            f"{point.released_counterions_per_monomer:.12g}"
        )
    print(
        "min_released_counterions_per_monomer="
        f"{counterion_sensitivity.min_released_counterions_per_monomer:.12g}"
    )
    print(
        "max_released_counterions_per_monomer="
        f"{counterion_sensitivity.max_released_counterions_per_monomer:.12g}"
    )
    print()
    print("counterion_binding_feasibility")
    print(
        "charged_sites_per_monomer="
        f"{counterion_binding_feasibility.charged_sites_per_monomer:.12g}"
    )
    print(
        "isotropic_bound_fraction="
        f"{counterion_binding_feasibility.isotropic_bound_fraction:.12g}"
    )
    print(
        "max_required_bound_fraction_drop_per_site="
        f"{counterion_binding_feasibility.max_required_bound_fraction_drop_per_site:.12g}"
    )
    print(
        "min_binding_constant_ratio="
        f"{counterion_binding_feasibility.min_binding_constant_ratio:.12g}"
    )
    print(f"all_feasible={counterion_binding_feasibility.all_feasible}")
    print(
        "salt_mM\treference_salt_mM\trequired_bound_fraction_drop_per_site\t"
        "nematic_bound_fraction\tbinding_constant_ratio\tcoefficient_residual"
    )
    for point in counterion_binding_feasibility.points:
        target = point.release_target
        print(
            f"{target.salt_mM:.12g}\t"
            f"{target.reference_salt_mM:.12g}\t"
            f"{point.required_bound_fraction_drop_per_site:.12g}\t"
            f"{point.nematic_bound_fraction:.12g}\t"
            f"{point.binding_constant_ratio:.12g}\t"
            f"{point.coefficient_residual:.12g}"
        )
    print()
    print("counterion_binding_free_energy_closure")
    print(
        "max_langmuir_site_free_energy_difference="
        f"{counterion_binding_free_energy.max_langmuir_site_free_energy_difference:.12g}"
    )
    print(
        "min_required_binding_bonus_per_released_counterion="
        f"{counterion_binding_free_energy.min_required_binding_bonus_per_released_counterion:.12g}"
    )
    print(
        "max_required_binding_bonus_per_released_counterion="
        f"{counterion_binding_free_energy.max_required_binding_bonus_per_released_counterion:.12g}"
    )
    print(f"all_feasible={counterion_binding_free_energy.all_feasible}")
    print(
        "salt_mM\treference_salt_mM\tlangmuir_site_free_energy_difference\t"
        "release_entropy_coefficient\tnet_counterion_coefficient\t"
        "remaining_coefficient_to_target\trequired_binding_bonus_per_released_counterion"
    )
    for point in counterion_binding_free_energy.points:
        target = point.feasibility_point.release_target
        print(
            f"{target.salt_mM:.12g}\t"
            f"{target.reference_salt_mM:.12g}\t"
            f"{point.langmuir_site_free_energy_difference:.12g}\t"
            f"{point.release_entropy_coefficient:.12g}\t"
            f"{point.net_counterion_coefficient:.12g}\t"
            f"{point.remaining_coefficient_to_target:.12g}\t"
            f"{point.required_binding_bonus_per_released_counterion:.12g}"
        )
    print()
    print("counterion_order_coupled_binding_closure")
    print(
        "isotropic_order_parameter="
        f"{counterion_order_coupled_binding.isotropic_order_parameter:.12g}"
    )
    print(
        "nematic_order_parameter="
        f"{counterion_order_coupled_binding.nematic_order_parameter:.12g}"
    )
    print(
        "order_parameter_gap="
        f"{counterion_order_coupled_binding.order_parameter_gap:.12g}"
    )
    print(
        "candidate_order_coupling="
        f"{counterion_order_coupled_binding.candidate_order_coupling:.12g}"
    )
    print(
        "min_required_order_coupling="
        f"{counterion_order_coupled_binding.min_required_order_coupling:.12g}"
    )
    print(
        "max_required_order_coupling="
        f"{counterion_order_coupled_binding.max_required_order_coupling:.12g}"
    )
    print(
        "max_abs_coefficient_residual="
        f"{counterion_order_coupled_binding.max_abs_coefficient_residual:.12g}"
    )
    print(f"closes_within_tolerance={counterion_order_coupled_binding.closes_within_tolerance}")
    print(
        "salt_mM\treference_salt_mM\trequired_order_coupling\t"
        "candidate_order_coupling\tpredicted_binding_bonus_per_released_counterion\t"
        "predicted_total_counterion_coefficient\tcoefficient_residual"
    )
    for point in counterion_order_coupled_binding.points:
        target = point.free_energy_point.feasibility_point.release_target
        print(
            f"{target.salt_mM:.12g}\t"
            f"{target.reference_salt_mM:.12g}\t"
            f"{point.required_order_coupling:.12g}\t"
            f"{point.candidate_order_coupling:.12g}\t"
            f"{point.predicted_binding_bonus_per_released_counterion:.12g}\t"
            f"{point.predicted_total_counterion_coefficient:.12g}\t"
            f"{point.coefficient_residual:.12g}"
        )
    print()
    print("counterion_binding_law_closure")
    print(
        "binding_constant_baseline_per_mM="
        f"{counterion_binding_law.binding_constant_baseline_per_mM:.12g}"
    )
    print(f"order_coupling={counterion_binding_law.order_coupling:.12g}")
    print(
        "max_abs_coefficient_residual="
        f"{counterion_binding_law.max_abs_coefficient_residual:.12g}"
    )
    print(f"closes_within_tolerance={counterion_binding_law.closes_within_tolerance}")
    print(
        "salt_mM\treference_salt_mM\tisotropic_bound_fraction\t"
        "nematic_bound_fraction\treleased_counterions_per_monomer\t"
        "predicted_total_counterion_coefficient\tcoefficient_residual"
    )
    for point in counterion_binding_law.points:
        print(
            f"{point.salt_mM:.12g}\t"
            f"{point.reference_salt_mM:.12g}\t"
            f"{point.isotropic_bound_fraction:.12g}\t"
            f"{point.nematic_bound_fraction:.12g}\t"
            f"{point.released_counterions_per_monomer:.12g}\t"
            f"{point.predicted_total_counterion_coefficient:.12g}\t"
            f"{point.coefficient_residual:.12g}"
        )
    print()
    print("counterion_binding_law_release_calibration")
    print(
        "min_release_matching_order_coupling="
        f"{counterion_binding_law_release_calibration.min_release_matching_order_coupling:.12g}"
    )
    print(
        "max_release_matching_order_coupling="
        f"{counterion_binding_law_release_calibration.max_release_matching_order_coupling:.12g}"
    )
    print(
        "min_bonus_deficit_per_released_counterion="
        f"{counterion_binding_law_release_calibration.min_bonus_deficit_per_released_counterion:.12g}"
    )
    print(
        "max_bonus_deficit_per_released_counterion="
        f"{counterion_binding_law_release_calibration.max_bonus_deficit_per_released_counterion:.12g}"
    )
    print(
        "salt_mM\treference_salt_mM\trelease_matching_order_coupling\t"
        "release_matching_bonus_per_released_counterion\t"
        "required_bonus_per_released_counterion\tbonus_deficit_per_released_counterion"
    )
    for point in counterion_binding_law_release_calibration.points:
        target = point.feasibility_point.release_target
        print(
            f"{target.salt_mM:.12g}\t"
            f"{target.reference_salt_mM:.12g}\t"
            f"{point.release_matching_order_coupling:.12g}\t"
            f"{point.release_matching_bonus_per_released_counterion:.12g}\t"
            f"{point.required_bonus_per_released_counterion:.12g}\t"
            f"{point.bonus_deficit_per_released_counterion:.12g}"
        )
    print()
    print("counterion_two_channel_binding_closure")
    print(
        "min_occupancy_order_coupling="
        f"{counterion_two_channel_binding.min_occupancy_order_coupling:.12g}"
    )
    print(
        "max_occupancy_order_coupling="
        f"{counterion_two_channel_binding.max_occupancy_order_coupling:.12g}"
    )
    print(
        "min_bonus_order_coupling="
        f"{counterion_two_channel_binding.min_bonus_order_coupling:.12g}"
    )
    print(
        "max_bonus_order_coupling="
        f"{counterion_two_channel_binding.max_bonus_order_coupling:.12g}"
    )
    print(
        "max_abs_coefficient_residual="
        f"{counterion_two_channel_binding.max_abs_coefficient_residual:.12g}"
    )
    print(f"closes_within_tolerance={counterion_two_channel_binding.closes_within_tolerance}")
    print(
        "salt_mM\treference_salt_mM\toccupancy_order_coupling\t"
        "bonus_order_coupling\treleased_counterions_per_monomer\t"
        "extra_order_bonus_coefficient\tpredicted_total_counterion_coefficient\t"
        "coefficient_residual"
    )
    for point in counterion_two_channel_binding.points:
        target = point.calibration_point.feasibility_point.release_target
        print(
            f"{target.salt_mM:.12g}\t"
            f"{target.reference_salt_mM:.12g}\t"
            f"{point.occupancy_order_coupling:.12g}\t"
            f"{point.bonus_order_coupling:.12g}\t"
            f"{point.released_counterions_per_monomer:.12g}\t"
            f"{point.extra_order_bonus_coefficient:.12g}\t"
            f"{point.predicted_total_counterion_coefficient:.12g}\t"
            f"{point.coefficient_residual:.12g}"
        )
    print()
    print("counterion_two_channel_thermodynamic_ledger")
    target = counterion_two_channel_thermodynamics.point.calibration_point.feasibility_point.release_target
    print(f"salt_mM={target.salt_mM:.12g}")
    print(f"reference_salt_mM={target.reference_salt_mM:.12g}")
    print(
        "molecular_length_density="
        f"{counterion_two_channel_thermodynamics.molecular_length_density:.12g}"
    )
    print(
        "release_entropy_free_energy_density="
        f"{counterion_two_channel_thermodynamics.release_entropy_free_energy_density:.12g}"
    )
    print(
        "langmuir_site_free_energy_density="
        f"{counterion_two_channel_thermodynamics.langmuir_site_free_energy_density:.12g}"
    )
    print(
        "occupancy_order_bonus_free_energy_density="
        f"{counterion_two_channel_thermodynamics.occupancy_order_bonus_free_energy_density:.12g}"
    )
    print(
        "extra_order_bonus_free_energy_density="
        f"{counterion_two_channel_thermodynamics.extra_order_bonus_free_energy_density:.12g}"
    )
    print(
        "total_counterion_free_energy_density="
        f"{counterion_two_channel_thermodynamics.total_counterion_free_energy_density:.12g}"
    )
    print(
        "total_counterion_chemical_potentials="
        + ",".join(
            f"{value:.12g}"
            for value in counterion_two_channel_thermodynamics.total_counterion_chemical_potentials
        )
    )
    print(
        "total_counterion_pressure="
        f"{counterion_two_channel_thermodynamics.total_counterion_pressure:.12g}"
    )


if __name__ == "__main__":
    main()

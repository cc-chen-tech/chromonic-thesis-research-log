"""Map the Langmuir cloud-shadow offset target onto order-coupled binding."""

from chromonic.unified_free_energy import (
    derive_unified_crowding_free_volume_order_coupling,
    derive_unified_order_coupled_langmuir_site_free_energy,
    diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
    scan_unified_ideal_crowder_concentration_window,
    scan_unified_virial_crowder_concentration_window,
    scan_unified_crowding_free_volume_pressure_window,
)


def main() -> None:
    target = 0.00122208136345
    print("unified_order_coupled_langmuir_reservoir")
    print(f"target_osmotic_offset_free_energy_density={target:.12g}")
    print("binding_law=ln K_alpha = ln K0 + epsilon_res S_alpha")
    for binding_constant in (0.001, 0.01, 0.1):
        diagnostic = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
            target_osmotic_offset_free_energy_density=target,
            low_activity=1.0,
            high_activity=100.0,
            isotropic_binding_constant=binding_constant,
            reservoir_site_density=1.0,
            isotropic_order_parameter=0.0,
            nematic_order_parameter=0.8,
            activity_name="salt_mM",
        )
        print(f"isotropic_binding_constant={binding_constant:.12g}")
        print(
            "  required_nematic_binding_multiplier="
            f"{diagnostic.langmuir.required_nematic_binding_multiplier:.12g}"
        )
        print(f"  order_parameter_gap={diagnostic.order_parameter_gap:.12g}")
        print(f"  required_order_coupling={diagnostic.required_order_coupling:.12g}")
        print(
            "  reconstructed_high_activity_offset="
            f"{diagnostic.reconstructed_high_activity_offset:.12g}"
        )
        print(
            "  can_close_cloud_shadow_pressure_target="
            f"{diagnostic.can_close_cloud_shadow_pressure_target}"
        )
        print(
            "  compatible_with_pressure_only_target="
            f"{diagnostic.compatible_with_pressure_only_target}"
        )
        print(
            "  required_order_coupling_sign="
            f"{diagnostic.required_order_coupling_sign}"
        )
        if binding_constant == 0.01:
            derivation = derive_unified_order_coupled_langmuir_site_free_energy(
                diagnostic,
            )
            print("  site_free_energy_derivation")
            print(f"    site_free_energy_form={derivation.site_free_energy_form}")
            print(
                "    isotropic_high_activity_occupancy="
                f"{derivation.isotropic_high_activity_occupancy:.12g}"
            )
            print(
                "    nematic_high_activity_occupancy="
                f"{derivation.nematic_high_activity_occupancy:.12g}"
            )
            print(
                "    max_abs_stationarity_residual="
                f"{derivation.max_abs_stationarity_residual:.12g}"
            )
            print(
                "    reconstructed_high_activity_offset="
                f"{derivation.reconstructed_high_activity_offset:.12g}"
            )
            print(
                "    high_activity_pressure_shift="
                f"{derivation.high_activity_pressure_shift:.12g}"
            )
            print(
                "    free_energy_minimization_derives_binding_law="
                f"{derivation.free_energy_minimization_derives_binding_law}"
            )
            crowding = derive_unified_crowding_free_volume_order_coupling(
                diagnostic,
                crowder_osmotic_pressure=0.25,
            )
            print("  crowding_free_volume_mechanism")
            print(f"    mechanism_form={crowding.mechanism_form}")
            print(
                "    crowder_osmotic_pressure="
                f"{crowding.crowder_osmotic_pressure:.12g}"
            )
            print(
                "    required_free_volume_per_order="
                f"{crowding.required_free_volume_per_order:.12g}"
            )
            print(
                "    required_free_volume_between_phases="
                f"{crowding.required_free_volume_between_phases:.12g}"
            )
            print(
                "    nematic_minus_isotropic_binding_bonus="
                f"{crowding.nematic_minus_isotropic_binding_bonus:.12g}"
            )
            print(
                "    can_reproduce_reservoir_offset="
                f"{crowding.can_reproduce_reservoir_offset}"
            )
            window = scan_unified_crowding_free_volume_pressure_window(
                diagnostic,
                crowder_osmotic_pressures=(0.025, 0.1, 0.25, 1.0),
                max_free_volume_between_phases=0.05,
            )
            print("  crowding_free_volume_pressure_window")
            print(
                "    max_free_volume_between_phases="
                f"{window.max_free_volume_between_phases:.12g}"
            )
            print(
                "    minimum_feasible_crowder_osmotic_pressure="
                f"{window.minimum_feasible_crowder_osmotic_pressure:.12g}"
            )
            print(
                "    infeasible_low_pressure_count="
                f"{window.infeasible_low_pressure_count}"
            )
            print(
                "    all_points_reproduce_reservoir_offset="
                f"{window.all_points_reproduce_reservoir_offset}"
            )
            for point, feasible in zip(window.points, window.feasible_flags):
                print(
                    "    point "
                    f"beta_Pi={point.crowder_osmotic_pressure:.12g} "
                    f"Delta_v_between={point.required_free_volume_between_phases:.12g} "
                    f"feasible={feasible}"
                )
            concentration = scan_unified_ideal_crowder_concentration_window(
                diagnostic,
                crowder_concentrations=(0.01, 0.05, 0.125, 0.5),
                site_volume_scale=2.0,
                max_free_volume_between_phases=0.05,
            )
            print("  ideal_crowder_concentration_window")
            print(f"    concentration_model={concentration.concentration_model}")
            print(f"    site_volume_scale={concentration.site_volume_scale:.12g}")
            print(
                "    minimum_feasible_crowder_concentration="
                f"{concentration.minimum_feasible_crowder_concentration:.12g}"
            )
            print(
                "    minimum_feasible_crowder_osmotic_pressure="
                f"{concentration.minimum_feasible_crowder_osmotic_pressure:.12g}"
            )
            for c_value, beta_pi, feasible in zip(
                concentration.crowder_concentrations,
                concentration.crowder_osmotic_pressures,
                concentration.feasible_flags,
            ):
                print(
                    "    point "
                    f"c_crowder={c_value:.12g} "
                    f"beta_Pi={beta_pi:.12g} "
                    f"feasible={feasible}"
                )
            virial = scan_unified_virial_crowder_concentration_window(
                diagnostic,
                crowder_concentrations=(0.01, 0.04, 0.05, 0.125),
                site_volume_scale=2.0,
                second_virial_coefficient=20.0,
                max_free_volume_between_phases=0.05,
            )
            print("  virial_crowder_concentration_window")
            print(f"    concentration_model={virial.concentration_model}")
            print(f"    site_volume_scale={virial.site_volume_scale:.12g}")
            print(
                "    second_virial_coefficient="
                f"{virial.second_virial_coefficient:.12g}"
            )
            print(
                "    minimum_feasible_crowder_concentration="
                f"{virial.minimum_feasible_crowder_concentration:.12g}"
            )
            print(
                "    minimum_feasible_crowder_osmotic_pressure="
                f"{virial.minimum_feasible_crowder_osmotic_pressure:.12g}"
            )
            for c_value, ideal, virial_part, beta_pi, feasible in zip(
                virial.crowder_concentrations,
                virial.ideal_pressure_component,
                virial.virial_pressure_component,
                virial.crowder_osmotic_pressures,
                virial.feasible_flags,
            ):
                print(
                    "    point "
                    f"c_crowder={c_value:.12g} "
                    f"ideal={ideal:.12g} "
                    f"virial={virial_part:.12g} "
                    f"beta_Pi={beta_pi:.12g} "
                    f"feasible={feasible}"
                )


if __name__ == "__main__":
    main()

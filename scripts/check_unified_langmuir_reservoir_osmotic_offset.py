"""Solve Langmuir reservoir parameters for the cloud-shadow osmotic target."""

from chromonic.unified_free_energy import (
    diagnose_unified_langmuir_reservoir_osmotic_offset,
)


def main() -> None:
    target = 0.00122208136345
    print("unified_langmuir_reservoir_osmotic_offset")
    print(f"target_osmotic_offset_free_energy_density={target:.12g}")
    for binding_constant in (0.001, 0.01, 0.1):
        diagnostic = diagnose_unified_langmuir_reservoir_osmotic_offset(
            target_osmotic_offset_free_energy_density=target,
            low_activity=1.0,
            high_activity=100.0,
            isotropic_binding_constant=binding_constant,
            reservoir_site_density=1.0,
            activity_name="salt_mM",
        )
        print(f"isotropic_binding_constant={binding_constant:.12g}")
        print(f"  model_form={diagnostic.model_form}")
        print(
            "  required_nematic_binding_multiplier="
            f"{diagnostic.required_nematic_binding_multiplier:.12g}"
        )
        print(
            "  nematic_binding_constant="
            f"{diagnostic.nematic_binding_constant:.12g}"
        )
        print(f"  high_activity_offset={diagnostic.high_activity_offset:.12g}")
        print(
            "  high_activity_pressure_shift="
            f"{diagnostic.high_activity_pressure_shift:.12g}"
        )
        print(
            "  equivalent_log_activity_susceptibility="
            f"{diagnostic.equivalent_log_activity_susceptibility:.12g}"
        )
        print(
            "  changes_length_chemical_potentials="
            f"{diagnostic.changes_length_chemical_potentials}"
        )
        print(
            "  can_close_cloud_shadow_pressure_target="
            f"{diagnostic.can_close_cloud_shadow_pressure_target}"
        )
        print(f"  mechanism_sign={diagnostic.mechanism_sign}")


if __name__ == "__main__":
    main()

"""Map the cloud-shadow osmotic target onto ideal reservoir activity windows."""

from chromonic.unified_free_energy import (
    diagnose_unified_reservoir_activity_osmotic_offset,
)


def main() -> None:
    target = 0.00122208136345
    print("unified_reservoir_activity_osmotic_offset")
    print(f"target_osmotic_offset_free_energy_density={target:.12g}")
    for low, high in ((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)):
        diagnostic = diagnose_unified_reservoir_activity_osmotic_offset(
            target_osmotic_offset_free_energy_density=target,
            low_activity=low,
            high_activity=high,
            activity_name="salt_mM",
        )
        print(f"activity_window={low:.12g}->{high:.12g} {diagnostic.activity_name}")
        print(f"  model_form={diagnostic.model_form}")
        print(f"  log_activity_ratio={diagnostic.log_activity_ratio:.12g}")
        print(
            "  required_reservoir_susceptibility="
            f"{diagnostic.required_reservoir_susceptibility:.12g}"
        )
        print(f"  high_activity_offset={diagnostic.high_activity_offset:.12g}")
        print(
            "  high_activity_pressure_shift="
            f"{diagnostic.high_activity_pressure_shift:.12g}"
        )
        print(
            "  changes_length_chemical_potentials="
            f"{diagnostic.changes_length_chemical_potentials}"
        )
        print(
            "  can_close_cloud_shadow_pressure_target="
            f"{diagnostic.can_close_cloud_shadow_pressure_target}"
        )
        print(f"  susceptibility_sign={diagnostic.susceptibility_sign}")


if __name__ == "__main__":
    main()

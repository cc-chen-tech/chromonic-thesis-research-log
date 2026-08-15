"""Score unified mechanisms against the Chapter 5 cloud-shadow osmotic target."""

import numpy as np

from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.unified_free_energy import (
    diagnose_unified_cloud_shadow_osmotic_mechanism_targets,
    diagnose_unified_counterion_molecular_channel,
    diagnose_unified_salt_screened_effective_diameter_response,
)


def main() -> None:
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

    print("unified_cloud_shadow_osmotic_mechanism_targets")
    print(
        "target_osmotic_offset_free_energy_density="
        f"{ledger.target_osmotic_offset_free_energy_density:.12g}"
    )
    print(f"required_cloud_pressure_shift={ledger.required_cloud_pressure_shift:.12g}")
    print(f"accepted_pure_offset_mechanism={ledger.accepted_pure_offset_mechanism}")
    print(f"next_mechanism_target={ledger.next_mechanism_target}")
    for candidate in ledger.candidates:
        print(f"candidate={candidate.mechanism_name}")
        print(f"  mechanism_type={candidate.mechanism_type}")
        print(f"  pressure_shift={candidate.pressure_shift:.12g}")
        print(f"  pressure_direction_matches={candidate.pressure_direction_matches}")
        print(f"  pressure_closure_fraction={candidate.pressure_closure_fraction:.12g}")
        print(
            "  changes_length_chemical_potentials="
            f"{candidate.changes_length_chemical_potentials}"
        )
        print(f"  can_close_target={candidate.can_close_target}")
        print(f"  status={candidate.status}")


if __name__ == "__main__":
    main()

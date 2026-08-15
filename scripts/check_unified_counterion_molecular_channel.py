"""Check the unified counterion molecular channel in F -> mu_l, Pi form."""

import numpy as np

from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.unified_free_energy import diagnose_unified_counterion_molecular_channel


def main() -> None:
    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    channel = diagnose_unified_counterion_molecular_channel(
        grid=grid,
        distribution=distribution,
        lengths=np.array([1.0, 2.0, 4.0]),
        aggregate_densities=np.array([0.45, 0.25, 0.1]),
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        counterion_molecular_coefficient=-0.0921303655465,
        maier_saupe_strength=0.0,
        azimuth_points=192,
    )

    print("unified_counterion_molecular_channel")
    print(f"channel_form={channel.channel_form}")
    print(
        "counterion_molecular_coefficient="
        f"{channel.counterion_molecular_coefficient:.12g}"
    )
    print(f"molecular_density={channel.molecular_density:.12g}")
    print(
        "counterion_free_energy_density="
        f"{channel.counterion_free_energy_density:.12g}"
    )
    print(f"counterion_pressure={channel.counterion_pressure:.12g}")
    print(
        "baseline_osmotic_pressure="
        f"{channel.baseline_thermodynamic_state.osmotic_pressure:.12g}"
    )
    print(f"corrected_osmotic_pressure={channel.corrected_osmotic_pressure:.12g}")
    print(
        "reservoir_assignment_pressure_shift="
        f"{channel.reservoir_assignment_pressure_shift:.12g}"
    )
    print(
        "max_abs_chemical_potential_gap_if_reservoir="
        f"{channel.max_abs_chemical_potential_gap_if_reservoir:.12g}"
    )
    print(
        "reservoir_assignment_preserves_channel="
        f"{channel.reservoir_assignment_preserves_channel}"
    )
    print(
        "supplies_negative_molecular_channel="
        f"{channel.supplies_negative_molecular_channel}"
    )
    print()
    print(
        "length\tdensity\tcounterion_mu\tcorrected_mu\t"
        "reservoir_mu\treservoir_gap"
    )
    for length, density, counterion_mu, corrected_mu, reservoir_mu, gap in zip(
        channel.baseline_thermodynamic_state.lengths,
        channel.baseline_thermodynamic_state.aggregate_densities,
        channel.counterion_chemical_potentials,
        channel.corrected_chemical_potentials,
        channel.reservoir_assignment_chemical_potentials,
        channel.chemical_potential_gap_if_reservoir,
    ):
        print(
            f"{length:.12g}\t"
            f"{density:.12g}\t"
            f"{counterion_mu:.12g}\t"
            f"{corrected_mu:.12g}\t"
            f"{reservoir_mu:.12g}\t"
            f"{gap:.12g}"
        )


if __name__ == "__main__":
    main()

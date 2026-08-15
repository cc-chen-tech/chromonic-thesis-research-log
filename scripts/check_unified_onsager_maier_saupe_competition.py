"""Check fixed-ODF competition between Onsager and Maier-Saupe length slopes."""

import numpy as np

from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.unified_free_energy import (
    diagnose_unified_onsager_maier_saupe_competition,
)


def main() -> None:
    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.4, 0.2, 0.1])
    kwargs = dict(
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
        **kwargs,
    )
    strengths = (
        0.0,
        0.5 * neutral.critical_maier_saupe_strength,
        neutral.critical_maier_saupe_strength,
        1.5 * neutral.critical_maier_saupe_strength,
    )

    print("unified_onsager_maier_saupe_competition")
    print(
        "critical_maier_saupe_strength="
        f"{neutral.critical_maier_saupe_strength:.12g}"
    )
    print(f"order_parameter={neutral.thermodynamic_state.free_energy.order_parameter:.12g}")
    print(
        "angular_excluded_volume_average="
        f"{neutral.thermodynamic_state.free_energy.angular_excluded_volume_average:.12g}"
    )
    print(f"molecular_density={neutral.thermodynamic_state.free_energy.molecular_density:.12g}")
    print()
    print(
        "epsilon\texcluded_length_coeff\tmeanfield_length_coeff\t"
        "net_length_coeff\tdominant_term\tlength_trend"
    )
    for strength in strengths:
        ledger = diagnose_unified_onsager_maier_saupe_competition(
            maier_saupe_strength=strength,
            **kwargs,
        )
        print(
            f"{strength:.12g}\t"
            f"{ledger.excluded_length_coefficient:.12g}\t"
            f"{ledger.meanfield_length_coefficient:.12g}\t"
            f"{ledger.net_length_coefficient:.12g}\t"
            f"{ledger.dominant_length_term}\t"
            f"{ledger.length_trend}"
        )


if __name__ == "__main__":
    main()

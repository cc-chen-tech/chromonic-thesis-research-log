"""Check salt-screened effective-diameter response in the unified free energy."""

import numpy as np

from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.unified_free_energy import (
    diagnose_unified_salt_screened_effective_diameter_response,
)


def main() -> None:
    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    response = diagnose_unified_salt_screened_effective_diameter_response(
        grid=grid,
        distribution=distribution,
        lengths=np.array([1.0, 2.0, 4.0]),
        aggregate_densities=np.array([0.4, 0.2, 0.1]),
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

    print("unified_salt_screened_effective_diameter_response")
    print(f"screening_model={response.screening_model}")
    print(f"hard_core_diameter={response.hard_core_diameter:.12g}")
    print(
        "screened_diameter_amplitude="
        f"{response.screened_diameter_amplitude:.12g}"
    )
    print(f"screening_decay_length_nm={response.screening_decay_length_nm:.12g}")
    print(f"salt_trend={response.salt_trend}")
    print(
        "all_excluded_responses_positive="
        f"{response.all_excluded_responses_positive}"
    )
    print(
        "can_supply_negative_molecular_channel="
        f"{response.can_supply_negative_molecular_channel}"
    )
    print()
    print(
        "screening_length_nm\tsalt_rank\teffective_diameter\t"
        "excluded_length_coeff\texcluded_pressure\tosmotic_pressure"
    )
    for point in response.points:
        print(
            f"{point.screening_length_nm:.12g}\t"
            f"{point.salt_rank}\t"
            f"{point.effective_diameter:.12g}\t"
            f"{point.excluded_length_coefficient:.12g}\t"
            f"{point.excluded_pressure:.12g}\t"
            f"{point.thermodynamic_state.osmotic_pressure:.12g}"
        )


if __name__ == "__main__":
    main()

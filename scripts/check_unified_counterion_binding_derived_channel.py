"""Derive the unified counterion channel from the Chapter 6 binding law."""

import numpy as np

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


def main() -> None:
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

    print("unified_counterion_binding_derived_channel")
    print(f"source_model={derived.source_model}")
    print(f"release_entropy_coefficient={derived.release_entropy_coefficient:.12g}")
    print(
        "langmuir_site_free_energy_difference="
        f"{derived.langmuir_site_free_energy_difference:.12g}"
    )
    print(
        "occupancy_order_bonus_coefficient="
        f"{derived.occupancy_order_bonus_coefficient:.12g}"
    )
    print(f"extra_order_bonus_coefficient={derived.extra_order_bonus_coefficient:.12g}")
    print(f"derived_molecular_coefficient={derived.derived_molecular_coefficient:.12g}")
    print(f"target_molecular_coefficient={derived.target_molecular_coefficient:.12g}")
    print(f"coefficient_residual={derived.coefficient_residual:.12g}")
    print(f"counterion_pressure={derived.channel.counterion_pressure:.12g}")
    print(
        "corrected_osmotic_pressure="
        f"{derived.channel.corrected_osmotic_pressure:.12g}"
    )
    print(
        "baseline_osmotic_pressure="
        f"{derived.channel.baseline_thermodynamic_state.osmotic_pressure:.12g}"
    )
    print(
        "binding_law_is_pressure_neutral="
        f"{derived.binding_law_is_pressure_neutral}"
    )
    print()
    print("length\tcounterion_mu\tcorrected_mu")
    for length, counterion_mu, corrected_mu in zip(
        derived.channel.baseline_thermodynamic_state.lengths,
        derived.channel.counterion_chemical_potentials,
        derived.channel.corrected_chemical_potentials,
    ):
        print(f"{length:.12g}\t{counterion_mu:.12g}\t{corrected_mu:.12g}")


if __name__ == "__main__":
    main()

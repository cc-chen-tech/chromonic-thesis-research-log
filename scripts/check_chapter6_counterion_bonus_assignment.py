"""Check molecular vs reservoir assignment of the counterion bonus."""

import numpy as np

from chromonic.chapter6_entropy import (
    Chapter6MolecularChannelMechanismLedger,
    diagnose_chapter6_counterion_binding_feasibility,
    diagnose_chapter6_counterion_binding_free_energy_closure,
    diagnose_chapter6_counterion_binding_law_release_calibration,
    diagnose_chapter6_counterion_bonus_assignment,
    diagnose_chapter6_counterion_release_salt_window_sensitivity,
    diagnose_chapter6_counterion_two_channel_binding_closure,
    diagnose_chapter6_counterion_two_channel_thermodynamic_ledger,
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
        salt_windows_mM=((1.0, 10.0), (1.0, 100.0), (1.0, 1000.0)),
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
    point = closure.points[1]
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.45, 0.25, 0.1])
    thermodynamic = diagnose_chapter6_counterion_two_channel_thermodynamic_ledger(
        point,
        lengths=lengths,
        number_densities=densities,
    )
    assignment = diagnose_chapter6_counterion_bonus_assignment(thermodynamic)

    print("chapter6_counterion_bonus_assignment")
    print(f"extra_order_bonus_coefficient={point.extra_order_bonus_coefficient:.12g}")
    print(
        "extra_order_bonus_free_energy_density="
        f"{thermodynamic.extra_order_bonus_free_energy_density:.12g}"
    )
    print(
        "molecular_assignment_pressure="
        f"{assignment.molecular_assignment_pressure:.12g}"
    )
    print(
        "reservoir_pressure_shift="
        f"{assignment.reservoir_pressure_shift:.12g}"
    )
    print(
        "max_abs_chemical_potential_gap_if_reservoir="
        f"{assignment.max_abs_chemical_potential_gap_if_reservoir:.12g}"
    )
    print(
        "reservoir_preserves_molecular_closure="
        f"{assignment.reservoir_preserves_molecular_closure}"
    )
    print()
    print(
        "length\tdensity\tmolecular_mu\treservoir_mu\t"
        "chemical_potential_gap"
    )
    for length, density, molecular_mu, reservoir_mu, gap in zip(
        thermodynamic.lengths,
        thermodynamic.number_densities,
        assignment.molecular_assignment_chemical_potentials,
        assignment.reservoir_assignment_chemical_potentials,
        assignment.chemical_potential_gap_if_reservoir,
    ):
        print(
            f"{length:.12g}\t{density:.12g}\t{molecular_mu:.12g}\t"
            f"{reservoir_mu:.12g}\t{gap:.12g}"
        )


if __name__ == "__main__":
    main()

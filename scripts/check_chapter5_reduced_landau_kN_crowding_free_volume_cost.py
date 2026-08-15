"""Check crowding/free-volume realization of reduced-Landau k_N."""

from chromonic.chapter5_residual import (
    derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy,
    diagnose_chapter5_reduced_landau_kN_binding_partition_target,
    diagnose_chapter5_reduced_landau_kN_crowding_free_volume_cost,
    diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target,
    diagnose_chapter5_reduced_landau_kN_standard_state_target,
    diagnose_chapter5_reduced_landau_low_order_coexistence_root,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    standard = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )
    partition = diagnose_chapter5_reduced_landau_kN_binding_partition_target(
        standard,
        activity=100.0,
        isotropic_binding_constant=0.01,
    )
    order = diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target(
        partition,
        grid=grid,
    )
    site = derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy(
        order,
    )

    print("chapter5_reduced_landau_kN_crowding_free_volume_cost")
    print(f"target_order_binding_penalty={site.order_binding_penalty:.12g}")
    print(f"order_parameter_gap={site.source.order_parameter_gap:.12g}")
    print("pressure,required_per_order,required_between_phases,feasible")
    for pressure in (0.025, 0.1, 0.25, 1.0):
        crowding = diagnose_chapter5_reduced_landau_kN_crowding_free_volume_cost(
            site,
            crowder_osmotic_pressure=pressure,
            max_excluded_volume_between_phases=0.01,
        )
        print(
            f"{crowding.crowder_osmotic_pressure:.12g},"
            f"{crowding.required_excluded_volume_per_order:.12g},"
            f"{crowding.required_excluded_volume_between_phases:.12g},"
            f"{crowding.feasible_under_volume_bound}"
        )
    reference = diagnose_chapter5_reduced_landau_kN_crowding_free_volume_cost(
        site,
        crowder_osmotic_pressure=0.25,
        max_excluded_volume_between_phases=0.01,
    )
    print(f"mechanism_form={reference.mechanism_form}")
    print(f"sign={reference.sign}")
    print(
        "reconstructed_order_binding_penalty="
        f"{reference.reconstructed_order_binding_penalty:.12g}"
    )
    print(
        "order_binding_penalty_residual="
        f"{reference.order_binding_penalty_residual:.12g}"
    )
    print(
        "site_free_energy_replay_preserved="
        f"{reference.site_free_energy_replay_preserved}"
    )


if __name__ == "__main__":
    main()

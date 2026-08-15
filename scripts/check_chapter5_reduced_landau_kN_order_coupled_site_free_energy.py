"""Check the site-free-energy derivation of reduced-Landau k_N."""

from chromonic.chapter5_residual import (
    derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy,
    diagnose_chapter5_reduced_landau_kN_binding_partition_target,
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
    derivation = derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy(
        order,
    )

    print("chapter5_reduced_landau_kN_order_coupled_site_free_energy")
    print(f"site_free_energy_form={derivation.site_free_energy_form}")
    print(f"activity={derivation.activity:.12g}")
    print(f"baseline_binding_constant={derivation.baseline_binding_constant:.12g}")
    print(f"order_binding_penalty={derivation.order_binding_penalty:.12g}")
    print(
        "isotropic_binding_constant="
        f"{derivation.isotropic_binding_constant:.12g}"
    )
    print(
        "nematic_binding_constant="
        f"{derivation.nematic_binding_constant:.12g}"
    )
    print(f"isotropic_occupancy={derivation.isotropic_occupancy:.12g}")
    print(f"nematic_occupancy={derivation.nematic_occupancy:.12g}")
    print(
        "isotropic_site_grand_potential="
        f"{derivation.isotropic_site_grand_potential:.12g}"
    )
    print(
        "nematic_site_grand_potential="
        f"{derivation.nematic_site_grand_potential:.12g}"
    )
    print(
        "max_abs_stationarity_residual="
        f"{derivation.max_abs_stationarity_residual:.12g}"
    )
    print(
        "reconstructed_binding_constant_ratio="
        f"{derivation.reconstructed_binding_constant_ratio:.12g}"
    )
    print(f"binding_ratio_residual={derivation.binding_ratio_residual:.12g}")
    print(
        "reconstructed_standard_state_shift="
        f"{derivation.reconstructed_standard_state_shift:.12g}"
    )
    print(
        "standard_state_shift_residual="
        f"{derivation.standard_state_shift_residual:.12g}"
    )
    print(
        "replayed_pressure_residual="
        f"{derivation.replayed_residual.pressure_residual:.12g}"
    )
    print(
        "replayed_max_chemical_potential_residual="
        f"{derivation.replayed_residual.max_chemical_potential_residual:.12g}"
    )
    print(
        "pressure_neutral_molecular_channel="
        f"{derivation.pressure_neutral_molecular_channel}"
    )
    print(
        "free_energy_minimization_derives_binding_law="
        f"{derivation.free_energy_minimization_derives_binding_law}"
    )


if __name__ == "__main__":
    main()

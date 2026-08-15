"""Check the two-state binding target for reduced-Landau k_N."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_reduced_landau_kN_binding_partition_target,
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

    print("chapter5_reduced_landau_kN_binding_partition_target")
    print(f"mechanism_kind={partition.mechanism_kind}")
    print(f"model_form={partition.model_form}")
    print(f"activity={partition.activity:.12g}")
    print(f"isotropic_binding_constant={partition.isotropic_binding_constant:.12g}")
    print(f"nematic_binding_constant={partition.nematic_binding_constant:.12g}")
    print(f"binding_constant_ratio={partition.binding_constant_ratio:.12g}")
    print(
        "isotropic_site_grand_potential="
        f"{partition.isotropic_site_grand_potential:.12g}"
    )
    print(
        "nematic_site_grand_potential="
        f"{partition.nematic_site_grand_potential:.12g}"
    )
    print(
        "reconstructed_standard_state_shift="
        f"{partition.reconstructed_standard_state_shift:.12g}"
    )
    print(
        "target_standard_state_shift="
        f"{partition.target_standard_state_shift:.12g}"
    )
    print(
        "standard_state_shift_residual="
        f"{partition.standard_state_shift_residual:.12g}"
    )
    print(
        "replayed_residual_matches_standard_target="
        f"{partition.replayed_residual_matches_standard_target}"
    )


if __name__ == "__main__":
    main()

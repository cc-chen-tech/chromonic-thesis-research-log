"""Check the order-coupled binding target for reduced-Landau k_N."""

from chromonic.chapter5_residual import (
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

    print("chapter5_reduced_landau_kN_order_coupled_binding_target")
    print(f"mechanism_kind={order.mechanism_kind}")
    print(f"binding_law={order.binding_law}")
    print(f"isotropic_order_parameter={order.isotropic_order_parameter:.12g}")
    print(f"nematic_order_parameter={order.nematic_order_parameter:.12g}")
    print(f"order_parameter_gap={order.order_parameter_gap:.12g}")
    print(
        "required_order_binding_penalty="
        f"{order.required_order_binding_penalty:.12g}"
    )
    print(
        "reconstructed_binding_constant_ratio="
        f"{order.reconstructed_binding_constant_ratio:.12g}"
    )
    print(
        "target_binding_constant_ratio="
        f"{order.target_binding_constant_ratio:.12g}"
    )
    print(f"binding_ratio_residual={order.binding_ratio_residual:.12g}")
    print(
        "reconstructed_standard_state_shift="
        f"{order.reconstructed_standard_state_shift:.12g}"
    )
    print(
        "target_standard_state_shift="
        f"{order.target_standard_state_shift:.12g}"
    )
    print(
        "standard_state_shift_residual="
        f"{order.standard_state_shift_residual:.12g}"
    )


if __name__ == "__main__":
    main()

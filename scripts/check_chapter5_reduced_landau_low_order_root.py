"""Check the I-N low-order root from a fixed-amplitude Landau reduction."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_reduced_landau_low_order_coexistence_root,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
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

    root = diagnostic.root
    residual = root.residual
    print("chapter5_reduced_landau_low_order_root")
    print(f"residual_kind={diagnostic.residual_kind}")
    print(f"target_fixed_amplitude={diagnostic.target_fixed_amplitude:.12g}")
    print(f"reduced_distance={diagnostic.reduced_point.reduced_distance:.12g}")
    print(f"d_rho={diagnostic.reduced_point.d_rho:.12g}")
    print(f"reduced_point_residual={diagnostic.reduced_point.max_abs_residual:.12g}")
    print(f"low_order_converged={root.converged}")
    print(f"aggregate_density={root.aggregate_density:.12g}")
    print(f"required_nematic_linear_shift={root.nematic_linear_shift:.12g}")
    print(f"pressure_residual={residual.pressure_residual:.12g}")
    print(f"global_molecule_residual={residual.global_molecule_residual:.12g}")
    print(f"projected_mu_gap={diagnostic.projected_mu_gap:.12g}")
    print(f"full_length_mu_gap={diagnostic.full_length_mu_gap:.12g}")
    print(f"fractionation_ratio={diagnostic.fractionation_ratio:.12g}")


if __name__ == "__main__":
    main()

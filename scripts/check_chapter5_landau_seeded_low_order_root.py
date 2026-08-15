"""Solve the low-order Chapter 5 coexistence root from a Landau nematic seed."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_low_order_coexistence_root,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_seeded_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        target_reduced_distance=0.01,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    root = diagnostic.root
    residual = root.residual
    print("chapter5_landau_seeded_low_order_root")
    print(f"residual_kind={diagnostic.residual_kind}")
    print(f"target_reduced_distance={diagnostic.target_reduced_distance:.12g}")
    print(f"d_rho={diagnostic.d_rho:.12g}")
    print(f"landau_seed_p2_amplitude={diagnostic.landau_seed_p2_amplitude:.12g}")
    print(f"modal_root_p2_amplitude={diagnostic.modal_root.coefficients[1]:.12g}")
    print(f"seed_to_root_relative_error={diagnostic.seed_to_root_relative_error:.12g}")
    print(f"modal_root_converged={diagnostic.modal_root.converged}")
    print(f"modal_max_abs_residual={diagnostic.modal_root.residual.max_abs_residual:.12g}")
    print(f"low_order_converged={root.converged}")
    print(f"aggregate_density={root.aggregate_density:.12g}")
    print(f"nematic_fraction={residual.nematic_fraction:.12g}")
    print(f"total_molecule_density={residual.total_molecule_density:.12g}")
    print(f"required_nematic_linear_shift={root.nematic_linear_shift:.12g}")
    print(f"pressure_residual={residual.pressure_residual:.12g}")
    print(f"global_molecule_residual={residual.global_molecule_residual:.12g}")
    print(f"projected_mu_gap={diagnostic.projected_mu_gap:.12g}")
    print(f"full_length_mu_gap={diagnostic.full_length_mu_gap:.12g}")
    print(f"fractionation_ratio={diagnostic.fractionation_ratio:.12g}")


if __name__ == "__main__":
    main()

"""Evaluate a Chapter 5 parent-binodal residual from a Landau nematic seed."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_parent_binodal_residual,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_seeded_parent_binodal_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        target_reduced_distance=0.01,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    residual = diagnostic.combined.binodal.residual
    print("chapter5_landau_seeded_parent_binodal_residual")
    print(f"residual_kind={diagnostic.residual_kind}")
    print(f"target_reduced_distance={diagnostic.target_reduced_distance:.12g}")
    print(f"d_rho={diagnostic.d_rho:.12g}")
    print(f"landau_seed_p2_amplitude={diagnostic.landau_seed_p2_amplitude:.12g}")
    print(f"modal_root_p2_amplitude={diagnostic.modal_root.coefficients[1]:.12g}")
    print(f"seed_to_root_relative_error={diagnostic.seed_to_root_relative_error:.12g}")
    print(f"modal_root_converged={diagnostic.modal_root.converged}")
    print(f"modal_max_abs_residual={diagnostic.combined.modal.max_abs_residual:.12g}")
    print(f"max_lever_rule_residual={residual.max_lever_rule_residual:.12g}")
    print(
        "max_chemical_potential_residual="
        f"{residual.max_chemical_potential_residual:.12g}"
    )
    print(f"pressure_residual={residual.pressure_residual:.12g}")
    print(f"combined_max_abs_residual={diagnostic.combined.max_abs_residual:.12g}")
    print(f"fractionation_ratio={diagnostic.fractionation_ratio:.12g}")


if __name__ == "__main__":
    main()

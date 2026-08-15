"""Map the near-critical Chapter 5 modal branch to I-N residual diagnostics."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_coexistence_residuals,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_coexistence_residuals(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        nematic_fraction=0.5,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_near_critical_coexistence_residuals")
    print(f"critical_d_rho={diagnostic.branch.critical_d_rho:.12g}")
    print(f"aggregate_density={diagnostic.aggregate_density:.12g}")
    print(f"nematic_fraction={diagnostic.nematic_fraction:.12g}")
    print(f"branch_converged={diagnostic.branch.converged}")
    print(f"max_abs_modal_residual={diagnostic.max_abs_modal_residual:.12g}")
    print(
        "max_chemical_potential_residual="
        f"{diagnostic.max_chemical_potential_residual:.12g}"
    )
    print(f"max_abs_pressure_residual={diagnostic.max_abs_pressure_residual:.12g}")
    print(
        "max_abs_global_molecule_residual="
        f"{diagnostic.max_abs_global_molecule_residual:.12g}"
    )
    print()
    print(
        "reduced_distance\td_rho\tp2\tfractionation_ratio\tfree_energy_delta\t"
        "max_mu_residual\tpressure_residual\tlinear_mu_projection"
    )
    for point in diagnostic.points:
        print(
            f"{point.reduced_distance:.12g}\t"
            f"{point.d_rho:.12g}\t"
            f"{point.nematic.p2_amplitude:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.free_energy_difference:.12g}\t"
            f"{point.residual.max_chemical_potential_residual:.12g}\t"
            f"{point.residual.pressure_residual:.12g}\t"
            f"{point.residual.chemical_potential_projection.coefficients[1]:.12g}"
        )


if __name__ == "__main__":
    main()

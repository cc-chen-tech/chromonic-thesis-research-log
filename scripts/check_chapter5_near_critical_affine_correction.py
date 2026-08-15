"""Affine reservoir correction for near-critical Chapter 5 I-N residuals."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_affine_coexistence_correction,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_affine_coexistence_correction(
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

    print("chapter5_near_critical_affine_correction")
    print(f"critical_d_rho={diagnostic.source.branch.critical_d_rho:.12g}")
    print(
        "source_max_chemical_potential_residual="
        f"{diagnostic.source.max_chemical_potential_residual:.12g}"
    )
    print(
        "max_corrected_chemical_potential_residual="
        f"{diagnostic.max_corrected_chemical_potential_residual:.12g}"
    )
    print(
        "max_required_aggregate_excess_magnitude="
        f"{diagnostic.max_required_aggregate_excess_magnitude:.12g}"
    )
    print()
    print(
        "reduced_distance\td_rho\tfractionation_ratio\t"
        "a_N_required\tk_N_required\tnonaffine_mu_residual"
    )
    for point in diagnostic.points:
        source = point.source
        print(
            f"{source.reduced_distance:.12g}\t"
            f"{source.d_rho:.12g}\t"
            f"{source.fractionation_ratio:.12g}\t"
            f"{point.required_aggregate_excess_coefficient:.12g}\t"
            f"{point.required_molecular_excess_coefficient:.12g}\t"
            f"{point.max_corrected_chemical_potential_residual:.12g}"
        )


if __name__ == "__main__":
    main()

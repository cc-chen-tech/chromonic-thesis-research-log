"""Check density-ratio degeneracy after near-critical k_N replay."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_kN_density_degeneracy,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_kN_density_degeneracy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        density_ratios=(0.98, 1.0, 1.02),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_near_critical_kN_density_degeneracy")
    print(
        "source_max_replayed_mu_residual="
        f"{diagnostic.source.max_replayed_chemical_potential_residual:.12g}"
    )
    print(f"max_unit_density_residual={diagnostic.max_unit_density_residual:.12g}")
    print(
        "max_pressure_linearity_error="
        f"{diagnostic.max_pressure_linearity_error:.12g}"
    )
    print(
        "max_global_molecule_residual="
        f"{diagnostic.max_abs_global_molecule_residual:.12g}"
    )
    print()
    print(
        "reduced_distance\tdensity_ratio\tpressure_residual\t"
        "mu_constant_residual\tmu_linear_residual\tmax_residual"
    )
    for point in diagnostic.points:
        source = point.source.source.source
        residual = point.residual
        print(
            f"{source.reduced_distance:.12g}\t"
            f"{point.density_ratio:.12g}\t"
            f"{residual.pressure_residual:.12g}\t"
            f"{residual.chemical_potential_constant_residual:.12g}\t"
            f"{residual.chemical_potential_linear_residual:.12g}\t"
            f"{residual.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()

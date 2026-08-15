"""Check pressure-active near-critical Chapter 5 cloud target closure."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_pressure_active_cloud_target,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_near_critical_pressure_active_cloud_target")
    print(
        "source_max_replayed_mu_residual="
        f"{diagnostic.source.max_replayed_chemical_potential_residual:.12g}"
    )
    print(f"target_density_ratio={diagnostic.target_density_ratio:.12g}")
    print(f"max_closed_residual={diagnostic.max_closed_residual:.12g}")
    print()
    print(
        "reduced_distance\tdensity_ratio\ta_N_required\tk_N_required\t"
        "q_N\tomega_N_required\tbaseline_pressure\tclosed_pressure\tclosed_mu"
    )
    for point in diagnostic.points:
        source = point.source.source.source
        print(
            f"{source.reduced_distance:.12g}\t"
            f"{point.density_ratio:.12g}\t"
            f"{point.required_aggregate_excess_coefficient:.12g}\t"
            f"{point.required_molecular_excess_coefficient:.12g}\t"
            f"{point.nematic_molecular_excess_quadratic_coefficient:.12g}\t"
            f"{point.required_osmotic_offset:.12g}\t"
            f"{point.baseline_residual.pressure_residual:.12g}\t"
            f"{point.closed_residual.pressure_residual:.12g}\t"
            f"{point.closed_residual.max_chemical_potential_residual:.12g}"
        )


if __name__ == "__main__":
    main()

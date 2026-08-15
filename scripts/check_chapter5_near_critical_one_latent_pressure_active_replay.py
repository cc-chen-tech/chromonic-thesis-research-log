"""Replay near-critical pressure-active cloud targets with one latent coordinate."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_pressure_active_cloud_target,
    fit_chapter5_near_critical_one_latent_pressure_active_replay,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    target = diagnose_chapter5_near_critical_pressure_active_cloud_target(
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
    replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )

    print("chapter5_near_critical_one_latent_pressure_active_replay")
    print(f"latent_source={replay.latent_source}")
    print(f"target_density_ratio={target.target_density_ratio:.12g}")
    print(f"aggregate_intercept={replay.aggregate_intercept:.12g}")
    print(f"aggregate_slope={replay.aggregate_slope:.12g}")
    print(f"molecular_intercept={replay.molecular_intercept:.12g}")
    print(f"molecular_slope={replay.molecular_slope:.12g}")
    print(f"osmotic_intercept={replay.osmotic_intercept:.12g}")
    print(f"osmotic_slope={replay.osmotic_slope:.12g}")
    print(f"max_parameter_error={replay.max_parameter_error:.12g}")
    print(f"max_replayed_residual={replay.max_replayed_residual:.12g}")
    print(f"within_tolerance={replay.within_tolerance}")
    print()
    print(
        "reduced_distance\tlatent\ta_error\tk_error\tomega_error\t"
        "replayed_pressure\treplayed_mu\tmax_replayed"
    )
    for point in replay.points:
        source = point.source.source.source.source
        print(
            f"{source.reduced_distance:.12g}\t"
            f"{point.latent_coordinate:.12g}\t"
            f"{point.aggregate_excess_error:.12g}\t"
            f"{point.molecular_excess_error:.12g}\t"
            f"{point.osmotic_offset_error:.12g}\t"
            f"{point.replayed_residual.pressure_residual:.12g}\t"
            f"{point.replayed_residual.max_chemical_potential_residual:.12g}\t"
            f"{point.max_replayed_residual:.12g}"
        )


if __name__ == "__main__":
    main()

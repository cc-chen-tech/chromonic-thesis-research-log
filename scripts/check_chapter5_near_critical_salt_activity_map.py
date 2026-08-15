"""Check log salt-activity embedding of the near-critical reservoir variable."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_pressure_active_cloud_target,
    diagnose_chapter5_near_critical_reservoir_stationarity_replay,
    diagnose_chapter5_near_critical_salt_activity_map,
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
    latent_replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )
    stationarity = diagnose_chapter5_near_critical_reservoir_stationarity_replay(
        latent_replay,
        tolerance=5e-7,
    )
    salt = diagnose_chapter5_near_critical_salt_activity_map(
        stationarity,
        salt_activity_min=1.0,
        salt_activity_max=100.0,
        tolerance=5e-7,
    )

    print("chapter5_near_critical_salt_activity_map")
    print(f"map_name={salt.map_name}")
    print(f"salt_activity_min={salt.salt_activity_min:.12g}")
    print(f"salt_activity_max={salt.salt_activity_max:.12g}")
    print(f"max_reconstructed_latent_error={salt.max_reconstructed_latent_error:.12g}")
    print(f"max_replayed_residual={salt.max_replayed_residual:.12g}")
    print(f"within_tolerance={salt.within_tolerance}")
    print()
    print(
        "normalized_control\tlatent\tsalt_activity\treconstructed_latent\t"
        "latent_error\treplayed_pressure\treplayed_mu\tmax_replayed"
    )
    for point in salt.points:
        residual = point.replayed_residual
        print(
            f"{point.source.normalized_control:.12g}\t"
            f"{point.source.predicted_latent_coordinate:.12g}\t"
            f"{point.salt_activity:.12g}\t"
            f"{point.reconstructed_latent_coordinate:.12g}\t"
            f"{point.latent_coordinate_error:.12g}\t"
            f"{residual.pressure_residual:.12g}\t"
            f"{residual.max_chemical_potential_residual:.12g}\t"
            f"{point.max_replayed_residual:.12g}"
        )


if __name__ == "__main__":
    main()

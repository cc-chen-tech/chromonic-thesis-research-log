"""Replay near-critical reservoir targets from a stationarity law."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_pressure_active_cloud_target,
    diagnose_chapter5_near_critical_reservoir_stationarity_replay,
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

    print("chapter5_near_critical_reservoir_stationarity_replay")
    print(f"stationarity_model={stationarity.stationarity_model}")
    print(f"gamma={stationarity.gamma:.12g}")
    print(f"control_min={stationarity.control_min:.12g}")
    print(f"control_max={stationarity.control_max:.12g}")
    print(f"max_latent_error={stationarity.max_latent_coordinate_error:.12g}")
    print(f"max_stationarity_residual={stationarity.max_stationarity_residual:.12g}")
    print(f"max_replayed_residual={stationarity.max_replayed_residual:.12g}")
    print(f"within_tolerance={stationarity.within_tolerance}")
    print()
    print(
        "normalized_control\ttarget_latent\tpredicted_latent\tlatent_error\t"
        "stationarity_residual\treplayed_pressure\treplayed_mu\tmax_replayed"
    )
    for point in stationarity.points:
        print(
            f"{point.normalized_control:.12g}\t"
            f"{point.target_latent_coordinate:.12g}\t"
            f"{point.predicted_latent_coordinate:.12g}\t"
            f"{point.latent_coordinate_error:.12g}\t"
            f"{point.stationarity_residual:.12g}\t"
            f"{point.replayed_residual.pressure_residual:.12g}\t"
            f"{point.replayed_residual.max_chemical_potential_residual:.12g}\t"
            f"{point.max_replayed_residual:.12g}"
        )


if __name__ == "__main__":
    main()

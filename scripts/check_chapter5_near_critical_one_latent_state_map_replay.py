"""Replay near-critical one-latent reservoir from reduced-distance state map."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_one_latent_state_map_replay,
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
    latent_replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )
    state_replay = diagnose_chapter5_near_critical_one_latent_state_map_replay(
        latent_replay,
        control_name="reduced_distance",
        tolerance=5e-7,
    )
    trend = state_replay.state_map.latent_coordinate

    print("chapter5_near_critical_one_latent_state_map_replay")
    print(f"control_name={state_replay.control_name}")
    print(f"control_origin={trend.control_origin:.12g}")
    print(f"latent_intercept={trend.intercept:.12g}")
    print(f"latent_slope={trend.slope:.12g}")
    print(f"latent_curvature={trend.curvature:.12g}")
    print(f"max_latent_error={state_replay.max_latent_coordinate_error:.12g}")
    print(f"max_replayed_residual={state_replay.max_replayed_residual:.12g}")
    print(f"within_tolerance={state_replay.within_tolerance}")
    print()
    print(
        "reduced_distance\ttarget_latent\tpredicted_latent\tlatent_error\t"
        "replayed_pressure\treplayed_mu\tmax_replayed"
    )
    for point in state_replay.points:
        print(
            f"{point.control_value:.12g}\t"
            f"{point.target_latent_coordinate:.12g}\t"
            f"{point.predicted_latent_coordinate:.12g}\t"
            f"{point.latent_coordinate_error:.12g}\t"
            f"{point.replayed_residual.pressure_residual:.12g}\t"
            f"{point.replayed_residual.max_chemical_potential_residual:.12g}\t"
            f"{point.max_replayed_residual:.12g}"
        )


if __name__ == "__main__":
    main()

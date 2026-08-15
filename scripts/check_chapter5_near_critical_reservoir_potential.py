"""Check reservoir potential behind the near-critical stationarity law."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_near_critical_pressure_active_cloud_target,
    diagnose_chapter5_near_critical_reservoir_potential,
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
    potential = diagnose_chapter5_near_critical_reservoir_potential(stationarity)

    print("chapter5_near_critical_reservoir_potential")
    print(f"potential_name={potential.potential_name}")
    print(f"gamma={stationarity.gamma:.12g}")
    print(f"max_gradient_magnitude={potential.max_gradient_magnitude:.12g}")
    print(f"min_curvature={potential.min_curvature:.12g}")
    print(f"max_endpoint_energy_excess={potential.max_endpoint_energy_excess:.12g}")
    print(f"stable={potential.stable}")
    print()
    print(
        "normalized_control\tlatent\tpotential\tgradient\tcurvature\t"
        "endpoint_energy_excess"
    )
    for point in potential.points:
        print(
            f"{point.source.normalized_control:.12g}\t"
            f"{point.source.predicted_latent_coordinate:.12g}\t"
            f"{point.potential_value:.12g}\t"
            f"{point.gradient:.12g}\t"
            f"{point.curvature:.12g}\t"
            f"{point.endpoint_energy_excess:.12g}"
        )


if __name__ == "__main__":
    main()

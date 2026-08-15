"""Scan full-length affine reservoir targets along a Chapter 5 branch."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_affine_reservoir_trend_replay_branch,
    diagnose_chapter5_parent_binodal_affine_reservoir_branch,
    fit_chapter5_affine_reservoir_branch_trends,
    fit_chapter5_one_latent_affine_reservoir,
    fit_chapter5_one_latent_affine_reservoir_state_map,
    diagnose_chapter5_one_latent_affine_reservoir_state_replay,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def build_comparison():
    """Return the standard Chapter 5 branch comparison used by this scan."""

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in factors)
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    return compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=branch,
        azimuth_points=128,
    )


def run_scan():
    """Return the standard full-length affine reservoir branch scan."""

    comparison = build_comparison()
    return diagnose_chapter5_parent_binodal_affine_reservoir_branch(
        comparison=comparison,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
    )


def main() -> None:
    comparison = build_comparison()
    scan = diagnose_chapter5_parent_binodal_affine_reservoir_branch(
        comparison=comparison,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
    )
    trends = fit_chapter5_affine_reservoir_branch_trends(scan)
    one_latent = fit_chapter5_one_latent_affine_reservoir(scan)
    state_map = fit_chapter5_one_latent_affine_reservoir_state_map(
        one_latent,
        control_name="d_rho",
    )
    replay = diagnose_chapter5_affine_reservoir_trend_replay_branch(
        comparison=comparison,
        targets=scan,
        trends=trends,
        tolerance=4e-3,
    )
    state_replay = diagnose_chapter5_one_latent_affine_reservoir_state_replay(
        comparison=comparison,
        targets=scan,
        fit=one_latent,
        state_map=state_map,
        tolerance=7e-4,
    )

    print("chapter5_parent_binodal_affine_reservoir_branch")
    print(f"isotropic_aggregate_density={scan.isotropic_aggregate_density:.12g}")
    print(f"nematic_aggregate_density={scan.nematic_aggregate_density:.12g}")
    print(f"nematic_fraction={scan.nematic_fraction:.12g}")
    print(
        "max_corrected_chemical_potential_residual="
        f"{scan.max_corrected_chemical_potential_residual:.12g}"
    )
    print(f"max_corrected_binodal_residual={scan.max_corrected_binodal_residual:.12g}")
    print(f"trend_control={trends.control_name}")
    print(f"trend_max_fit_residual={trends.max_fit_residual:.12g}")
    print(f"replay_max_abs_residual={replay.max_abs_residual:.12g}")
    print(f"replay_within_tolerance={replay.within_tolerance}")
    print(f"one_latent_max_parameter_error={one_latent.max_parameter_error:.12g}")
    print(f"one_latent_latent_monotone={one_latent.latent_monotone_increasing}")
    print(f"state_map_control={state_map.control_name}")
    print(f"state_map_max_latent_fit_residual={state_map.max_fit_residual:.12g}")
    print(f"state_replay_max_abs_residual={state_replay.max_abs_residual:.12g}")
    print(f"state_replay_within_tolerance={state_replay.within_tolerance}")
    print(
        "one_latent_a_N="
        f"{one_latent.aggregate_intercept:.12g},"
        f"{one_latent.aggregate_slope:.12g}"
    )
    print(
        "one_latent_k_N="
        f"{one_latent.molecular_intercept:.12g},"
        f"{one_latent.molecular_slope:.12g}"
    )
    print(
        "one_latent_omega_N="
        f"{one_latent.osmotic_intercept:.12g},"
        f"{one_latent.osmotic_slope:.12g}"
    )
    print(
        "trend_a_N="
        f"{trends.nematic_aggregate_excess_coefficient.intercept:.12g},"
        f"{trends.nematic_aggregate_excess_coefficient.slope:.12g},"
        f"{trends.nematic_aggregate_excess_coefficient.curvature:.12g}"
    )
    print(
        "trend_k_N="
        f"{trends.nematic_molecular_excess_coefficient.intercept:.12g},"
        f"{trends.nematic_molecular_excess_coefficient.slope:.12g},"
        f"{trends.nematic_molecular_excess_coefficient.curvature:.12g}"
    )
    print(
        "trend_omega_N="
        f"{trends.nematic_osmotic_offset_free_energy_density.intercept:.12g},"
        f"{trends.nematic_osmotic_offset_free_energy_density.slope:.12g},"
        f"{trends.nematic_osmotic_offset_free_energy_density.curvature:.12g}"
    )
    print()
    print(
        "d_rho\tfractionation_ratio\tlatent_z\tpredicted_z\ta_N\tk_N\tomega_N\t"
        "max_corrected_mu\tmax_corrected_binodal\treplay_residual\tstate_replay_residual"
    )
    for point, replay_point, latent_point, state_point in zip(
        scan.points,
        replay.points,
        one_latent.points,
        state_replay.points,
    ):
        calibration = point.calibration
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{latent_point.latent_coordinate:.12g}\t"
            f"{state_point.predicted_latent_coordinate:.12g}\t"
            f"{calibration.nematic_aggregate_excess_coefficient:.12g}\t"
            f"{calibration.nematic_molecular_excess_coefficient:.12g}\t"
            f"{calibration.nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{calibration.max_corrected_chemical_potential_residual:.12g}\t"
            f"{calibration.max_corrected_binodal_residual:.12g}\t"
            f"{replay_point.max_abs_residual:.12g}\t"
            f"{state_point.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()

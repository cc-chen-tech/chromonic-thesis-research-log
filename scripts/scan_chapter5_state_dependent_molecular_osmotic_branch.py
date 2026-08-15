"""Replay a state-dependent molecular/osmotic Chapter 5 closure branch."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    diagnose_chapter5_state_dependent_molecular_osmotic_branch,
    fit_chapter5_molecular_osmotic_closure_trends,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    aggregate_density = 2.0
    nematic_fraction = 0.5
    nematic_molecular_excess_quadratic_coefficient = 0.004
    initial_p2 = 0.04
    closure_tolerance = 1e-8
    replay_tolerance = 6e-4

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
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + initial_p2 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=closure_tolerance,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    replay = diagnose_chapter5_state_dependent_molecular_osmotic_branch(
        comparison=comparison,
        closure=closure,
        trends=trends,
        tolerance=replay_tolerance,
    )

    print("chapter5_state_dependent_molecular_osmotic_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"control_name={replay.control_name}")
    print(f"replay_tolerance={replay_tolerance:.12g}")
    print(f"branch_converged={continuation.converged}")
    print(f"pointwise_closure_closed={closure.closed}")
    print(f"state_dependent_within_tolerance={replay.within_tolerance}")
    print(f"state_dependent_max_abs_residual={replay.max_abs_residual:.12g}")
    print()
    print(
        "d_rho\tcontrol_value\ttarget_linear_shift\tpredicted_target_shift\t"
        "predicted_k_N\tpredicted_omega_N\tpressure_residual\t"
        "linear_residual\tmax_abs_residual\twithin_tolerance"
    )
    for point in replay.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.control_value:.12g}\t"
            f"{point.target_linear_shift:.12g}\t"
            f"{point.predicted_target_linear_shift:.12g}\t"
            f"{point.predicted_nematic_molecular_excess_coefficient:.12g}\t"
            f"{point.predicted_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{point.pressure_residual:.12g}\t"
            f"{point.chemical_potential_linear_residual:.12g}\t"
            f"{point.max_abs_residual:.12g}\t"
            f"{point.within_tolerance}"
        )


if __name__ == "__main__":
    main()

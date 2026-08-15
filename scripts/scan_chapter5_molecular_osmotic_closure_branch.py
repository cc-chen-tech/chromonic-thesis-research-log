"""Scan required molecular/osmotic closure parameters along a Chapter 5 branch."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_molecular_osmotic_closure_branch,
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
    tolerance = 1e-8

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
        tolerance=tolerance,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )

    print("chapter5_molecular_osmotic_closure_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(
        "nematic_molecular_excess_quadratic_coefficient="
        f"{nematic_molecular_excess_quadratic_coefficient:.12g}"
    )
    print(f"tolerance={tolerance:.12g}")
    print(f"branch_converged={continuation.converged}")
    print(f"closure_closed={closure.closed}")
    print()
    print(
        "d_rho\ttotal_molecule_density\ttarget_linear_shift\t"
        "nematic_molecular_excess_coefficient\t"
        "nematic_osmotic_offset_free_energy_density\t"
        "isotropic_mean_length\tnematic_mean_length\tfractionation_ratio\t"
        "max_abs_residual\tclosed"
    )
    for point in closure.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.total_molecule_density:.12g}\t"
            f"{point.target_linear_shift:.12g}\t"
            f"{point.nematic_molecular_excess_coefficient:.12g}\t"
            f"{point.nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{point.isotropic_mean_length:.12g}\t"
            f"{point.nematic_mean_length:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.max_abs_residual:.12g}\t"
            f"{point.closed}"
        )

    print()
    print("trend_fit")
    print(
        "response\tcontrol\tcontrol_origin\tintercept\tslope\tcurvature\t"
        "max_fit_residual"
    )
    for trend in (
        trends.target_linear_shift,
        trends.nematic_molecular_excess_coefficient,
        trends.nematic_osmotic_offset_free_energy_density,
    ):
        print(
            f"{trend.response_name}\t"
            f"{trend.control_name}\t"
            f"{trend.control_origin:.12g}\t"
            f"{trend.intercept:.12g}\t"
            f"{trend.slope:.12g}\t"
            f"{trend.curvature:.12g}\t"
            f"{trend.max_fit_residual:.12g}"
        )


if __name__ == "__main__":
    main()

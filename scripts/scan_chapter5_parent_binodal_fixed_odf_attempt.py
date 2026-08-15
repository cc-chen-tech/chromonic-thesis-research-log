"""Run a nontrivial fixed-ODF parent-binodal attempt for Chapter 5."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_residual import (
    chapter5_coexistence_phase_state,
    compare_chapter5_branch_free_energy,
    solve_chapter5_parent_binodal_fixed_odf_root,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def run_attempt():
    """Return the fixed-ODF nontrivial parent-binodal attempt."""

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=(d_rho,),
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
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

    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.9,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.1,
    )
    initial_nematic_fraction = 0.37
    parent = (
        (1.0 - initial_nematic_fraction) * isotropic.aggregate_count_densities
        + initial_nematic_fraction * nematic.aggregate_count_densities
    )
    root = solve_chapter5_parent_binodal_fixed_odf_root(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        nematic_diagnostic=comparison.entries[0].nematic,
        initial_log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        initial_log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        initial_nematic_fraction_logit=np.log(
            initial_nematic_fraction / (1.0 - initial_nematic_fraction)
        ),
        max_iterations=12,
        tolerance=1e-9,
    )
    return root


def main() -> None:
    root = run_attempt()
    residual = root.result.residual

    print("chapter5_parent_binodal_fixed_odf_attempt")
    print("d_rho = 4.56936668591")
    print(f"converged = {root.converged}")
    print(f"iterations = {root.iterations}")
    print(f"residual_norm_history = {root.residual_norm_history}")
    print(f"step_norm_history = {root.step_norm_history}")
    print(f"max_abs_residual = {root.result.max_abs_residual:.12g}")
    print(f"max_chemical_potential_residual = {residual.max_chemical_potential_residual:.12g}")
    print(f"pressure_residual = {residual.pressure_residual:.12g}")
    print(f"max_lever_rule_residual = {residual.max_lever_rule_residual:.12g}")
    print(f"nematic_fraction = {residual.nematic_fraction:.12g}")
    print(f"isotropic_mean_length = {root.result.isotropic.mean_length:.12g}")
    print(f"nematic_mean_length = {root.result.nematic.mean_length:.12g}")
    print(
        "fractionation_ratio = "
        f"{root.result.nematic.mean_length / root.result.isotropic.mean_length:.12g}"
    )
    print(f"max_stationarity_residual = {residual.max_stationarity_residual:.12g}")


if __name__ == "__main__":
    main()

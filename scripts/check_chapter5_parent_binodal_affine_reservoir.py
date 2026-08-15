"""Check the full-length affine reservoir calibration for a Chapter 5 branch point."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_residual import (
    calibrate_chapter5_parent_binodal_affine_reservoir,
    chapter5_coexistence_phase_state,
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_field_legendre_modes,
    evaluate_chapter5_parent_binodal_modal_residual_from_log_state,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def run_diagnostic():
    """Return the affine reservoir calibration at the standard nontrivial point."""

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
    point = continuation.points[0]
    modal_projection = diagnose_chapter5_field_legendre_modes(
        grid=grid,
        field=point.field,
        max_degree=6,
    )
    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.9,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.1,
    )
    nematic_fraction = 0.37
    parent = (
        (1.0 - nematic_fraction) * isotropic.aggregate_count_densities
        + nematic_fraction * nematic.aggregate_count_densities
    )
    combined = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        degrees=modal_projection.degrees,
        nematic_coefficients=modal_projection.coefficients,
        nematic_beta_lambda_1=point.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=np.log(
            nematic_fraction / (1.0 - nematic_fraction)
        ),
        azimuth_points=128,
    )
    return calibrate_chapter5_parent_binodal_affine_reservoir(
        combined.binodal.residual,
    )


def main() -> None:
    calibration = run_diagnostic()

    print("chapter5_parent_binodal_affine_reservoir")
    print(
        "nematic_aggregate_excess_coefficient = "
        f"{calibration.nematic_aggregate_excess_coefficient:.12g}"
    )
    print(
        "nematic_molecular_excess_coefficient = "
        f"{calibration.nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "nematic_osmotic_offset_free_energy_density = "
        f"{calibration.nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "max_corrected_chemical_potential_residual = "
        f"{calibration.max_corrected_chemical_potential_residual:.12g}"
    )
    print(
        "corrected_pressure_residual = "
        f"{calibration.corrected_pressure_residual:.12g}"
    )
    print(
        "max_corrected_binodal_residual = "
        f"{calibration.max_corrected_binodal_residual:.12g}"
    )


if __name__ == "__main__":
    main()

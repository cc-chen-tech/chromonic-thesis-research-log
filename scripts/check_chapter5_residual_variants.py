"""Compare Chapter 5 definition-consistent and printed field residuals."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_single_phase_residual_variants,
    solve_chapter5_modal_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid

import numpy as np


def print_comparison(label, comparison) -> None:
    print(label)
    print(f"d_rho={comparison.d_rho:.12g}")
    print(f"beta_lambda_1={comparison.beta_lambda_1:.12g}")
    print(
        "definition_max_field_residual="
        f"{comparison.max_definition_field_residual:.12g}"
    )
    print(f"printed_max_field_residual={comparison.max_printed_field_residual:.12g}")
    print(
        "max_field_update_difference="
        f"{comparison.max_field_update_difference:.12g}"
    )
    print(f"scalar_residual_difference={comparison.scalar_residual_difference:.12g}")
    print()


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=48)

    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=0.8,
        lmax=lmax,
    )
    isotropic_comparison = diagnose_chapter5_single_phase_residual_variants(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=isotropic_branch.d_rho,
        lmax=lmax,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=256,
    )

    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    if not modal_branch.converged:
        raise RuntimeError("modal branch did not converge")
    nematic_point = modal_branch.points[-1]
    nematic_comparison = diagnose_chapter5_single_phase_residual_variants(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=nematic_point.d_rho,
        lmax=lmax,
        field=nematic_point.root.residual.field,
        beta_lambda_1=nematic_point.root.beta_lambda_1,
        azimuth_points=128,
    )

    print("chapter5_residual_variant_comparison")
    print("definition=H source includes length factor l")
    print("printed=literal printed final quotient omits that l")
    print()
    print_comparison("isotropic_branch", isotropic_comparison)
    print_comparison("nematic_modal_branch", nematic_comparison)


if __name__ == "__main__":
    main()

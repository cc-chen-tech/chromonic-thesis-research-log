"""Close low-order Chapter 5 coexistence targets with a named length penalty."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    solve_chapter5_nematic_length_penalty_coexistence_root,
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
    factor = 1.2
    total_molecule_density = 2.13755890267
    nematic_fraction = 0.5
    initial_p2 = 0.04
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = factor * critical.d_rho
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
    result = solve_chapter5_nematic_length_penalty_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )

    print("chapter5_nematic_length_penalty")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"aggregate_density={result.aggregate_density:.12g}")
    print(f"correction_kind={result.correction.kind}")
    print(f"correction_strength={result.correction.strength:.12g}")
    print(
        "max_chemical_potential_shift="
        f"{max(result.correction.chemical_potential_shifts):.12g}"
    )
    print(f"converged={result.converged}")
    print(
        "shifted_projection_coefficients="
        + ",".join(
            f"{value:.12g}"
            for value in result.residual.chemical_potential_projection.coefficients
        )
    )
    print(f"pressure_residual={result.residual.pressure_residual:.12g}")
    print(f"global_molecule_residual={result.residual.global_molecule_residual:.12g}")
    print(f"phase_fraction_residual={result.residual.phase_fraction_residual:.12g}")
    print(f"max_chemical_potential_residual={result.residual.max_chemical_potential_residual:.12g}")


if __name__ == "__main__":
    main()

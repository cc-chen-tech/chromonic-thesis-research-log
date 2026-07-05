"""Build the first explicit Chapter 5 I-N coexistence residual scaffold."""

from chromonic.chapter5_residual import (
    chapter5_coexistence_phase_state,
    chapter5_in_coexistence_residual,
    compare_chapter5_branch_free_energy,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factor = 1.2
    aggregate_density = 2.0
    nematic_fraction = 0.35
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
    entry = comparison.entries[0]
    isotropic = chapter5_coexistence_phase_state(
        entry.isotropic,
        aggregate_density=aggregate_density,
    )
    nematic = chapter5_coexistence_phase_state(
        entry.nematic,
        aggregate_density=aggregate_density,
    )
    total_molecule_density = (
        (1.0 - nematic_fraction) * isotropic.molecule_density
        + nematic_fraction * nematic.molecule_density
    )
    residual = chapter5_in_coexistence_residual(
        isotropic=isotropic,
        nematic=nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )

    print("chapter5_coexistence_residual")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"iso_stationarity_residual={isotropic.stationarity_residual:.12g}")
    print(f"nem_stationarity_residual={nematic.stationarity_residual:.12g}")
    print(f"pressure_residual={residual.pressure_residual:.12g}")
    print(f"global_molecule_residual={residual.global_molecule_residual:.12g}")
    print(f"phase_fraction_residual={residual.phase_fraction_residual:.12g}")
    print(f"max_chemical_potential_residual={residual.max_chemical_potential_residual:.12g}")
    print(
        "projection_coefficients="
        + ",".join(f"{value:.12g}" for value in residual.chemical_potential_projection.coefficients)
    )
    print(
        "projection_max_reconstruction_residual="
        f"{residual.chemical_potential_projection.max_reconstruction_residual:.12g}"
    )
    print()
    print("length\tchemical_potential_residual")
    for length, value in zip(residual.lengths, residual.chemical_potential_residuals):
        print(f"{length:.0f}\t{value:.12g}")


if __name__ == "__main__":
    main()

"""Evaluate the Parsons-Lee density-derivative chemical-potential scaffold."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_parsons_lee_length_penalty_coexistence,
    solve_chapter5_single_phase_branch,
)
from chromonic.finite_density import (
    parsons_lee_density_derivative_chemical_potential_shifts,
    parsons_lee_scale_derivative,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2
from chromonic.phase import project_length_residual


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
    matched = diagnose_chapter5_parsons_lee_length_penalty_coexistence(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    packing_length_scale = matched.correction.packing_fraction / total_molecule_density
    shifts = parsons_lee_density_derivative_chemical_potential_shifts(
        lengths=matched.correction.lengths,
        packing_fraction=matched.correction.packing_fraction,
        onsager_free_energy_density=comparison.entries[0].nematic.excluded_volume_term,
        packing_length_scale=packing_length_scale,
    )
    projection = project_length_residual(matched.correction.lengths, shifts, basis_order=2)
    target = matched.target_linear_shift

    print("chapter5_parsons_lee_density_derivative")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"packing_fraction={matched.correction.packing_fraction:.12g}")
    print(f"packing_length_scale={packing_length_scale:.12g}")
    print(
        "parsons_lee_scale_derivative="
        f"{parsons_lee_scale_derivative(matched.correction.packing_fraction):.12g}"
    )
    print(f"onsager_free_energy_density={comparison.entries[0].nematic.excluded_volume_term:.12g}")
    print(f"target_linear_shift={target:.12g}")
    print(
        "density_derivative_projection="
        + ",".join(f"{value:.12g}" for value in projection.coefficients)
    )
    print(f"linear_shift_ratio={projection.coefficients[1] / target:.12g}")
    print(f"projection_residual={projection.max_reconstruction_residual:.12g}")
    print()
    print("length\tdensity_derivative_shift")
    for length, shift in zip(matched.correction.lengths, shifts):
        print(f"{length:.0f}\t{shift:.12g}")


if __name__ == "__main__":
    main()

"""Match a Chapter 5 Parsons-Lee length penalty to the low-order target."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_parsons_lee_length_penalty_coexistence,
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
    strength = 1.0
    length_scale = 1.0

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
    result = diagnose_chapter5_parsons_lee_length_penalty_coexistence(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
        strength=strength,
        length_scale=length_scale,
    )

    print("chapter5_parsons_lee_length_penalty")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"aggregate_density={result.aggregate_density:.12g}")
    print(f"correction_kind={result.correction.kind}")
    print(f"strength={result.correction.strength:.12g}")
    print(f"length_scale={result.correction.length_scale:.12g}")
    print(f"packing_fraction={result.correction.packing_fraction:.12g}")
    print(f"parsons_lee_scale={result.correction.parsons_lee_scale:.12g}")
    print(f"excess_scale={result.correction.excess_scale:.12g}")
    print(f"target_linear_shift={result.target_linear_shift:.12g}")
    print(
        "raw_affine_projection="
        + ",".join(
            f"{value:.12g}"
            for value in result.correction.raw_affine_projection.coefficients
        )
    )
    print(
        "gauge_adjusted_affine_projection="
        + ",".join(
            f"{value:.12g}"
            for value in result.correction.gauge_adjusted_affine_projection.coefficients
        )
    )
    print(
        "corrected_projection_coefficients="
        + ",".join(f"{value:.12g}" for value in result.corrected_projection.coefficients)
    )
    print(f"low_order_converged={result.low_order_converged}")
    print(
        "max_corrected_chemical_potential_residual="
        f"{result.max_corrected_chemical_potential_residual:.12g}"
    )
    print()
    print("length\traw_shift\tgauge_adjusted_shift\tcorrected_residual")
    for length, raw_shift, adjusted_shift, corrected_residual in zip(
        result.correction.lengths,
        result.correction.raw_chemical_potential_shifts,
        result.correction.gauge_adjusted_chemical_potential_shifts,
        result.corrected_chemical_potential_residuals,
    ):
        print(
            f"{length:.0f}\t{raw_shift:.12g}\t"
            f"{adjusted_shift:.12g}\t{corrected_residual:.12g}"
        )


if __name__ == "__main__":
    main()

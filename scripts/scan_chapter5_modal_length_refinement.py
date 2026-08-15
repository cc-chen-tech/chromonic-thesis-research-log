"""Check Chapter 5 finite-modal roots against aggregate-length cutoff."""

from chromonic.chapter5_residual import diagnose_chapter5_modal_length_refinement


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax_values = (10, 12, 14)
    d_rho_factors = (1.2, 1.3, 1.4, 1.5)
    grid_points = 40
    max_degree = 8
    initial_p2 = 0.04
    azimuth_points = 128

    refinement = diagnose_chapter5_modal_length_refinement(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax_values=lmax_values,
        d_rho_factors=d_rho_factors,
        grid_points=grid_points,
        max_degree=max_degree,
        initial_p2=initial_p2,
        azimuth_points=azimuth_points,
        branch_tolerance=5e-9,
        modal_tolerance=1e-10,
    )

    print("chapter5_modal_length_refinement")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax_values={','.join(str(value) for value in lmax_values)}")
    print(f"d_rho_values={','.join(f'{value:.12g}' for value in refinement.d_rho_values)}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"reference_lmax={refinement.reference_lmax}")
    print(f"reference_beta_lambda_1={refinement.reference_beta_lambda_1:.12g}")
    print(
        "reference_coefficients="
        + ",".join(f"{coefficient:.12g}" for coefficient in refinement.reference_coefficients)
    )
    print()
    print(
        "lmax\tbranch_converged\troot_converged\titerations\t"
        "max_abs_residual\tmax_coefficient_error\tbeta_lambda_error\tcoefficients"
    )
    for item in refinement.points:
        coefficients = ",".join(
            f"{coefficient:.12g}" for coefficient in item.root.coefficients
        )
        print(
            f"{item.lmax}\t"
            f"{item.branch_converged}\t"
            f"{item.root.converged}\t"
            f"{item.root.iterations}\t"
            f"{item.root.residual.max_abs_residual:.12g}\t"
            f"{item.max_coefficient_error:.12g}\t"
            f"{item.beta_lambda_error:.12g}\t"
            f"{coefficients}"
        )


if __name__ == "__main__":
    main()

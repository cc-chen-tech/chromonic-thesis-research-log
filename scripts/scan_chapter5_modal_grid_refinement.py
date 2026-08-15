"""Check Chapter 5 finite-modal roots against angular-grid refinement."""

from chromonic.chapter5_residual import diagnose_chapter5_modal_grid_refinement


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    d_rho_factors = (1.2, 1.3, 1.4, 1.5)
    grid_points = (32, 40, 48)
    max_degree = 8
    initial_p2 = 0.04
    azimuth_points = 128

    refinement = diagnose_chapter5_modal_grid_refinement(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        d_rho_factors=d_rho_factors,
        grid_points=grid_points,
        max_degree=max_degree,
        initial_p2=initial_p2,
        azimuth_points=azimuth_points,
        branch_tolerance=5e-9,
        modal_tolerance=1e-10,
    )

    print("chapter5_modal_grid_refinement")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"d_rho_factors={','.join(str(factor) for factor in d_rho_factors)}")
    print(f"max_degree={max_degree}")
    print(f"reference_grid_points={refinement.reference_grid_points}")
    print(f"reference_beta_lambda_1={refinement.reference_beta_lambda_1:.12g}")
    print(
        "reference_coefficients="
        + ",".join(f"{coefficient:.12g}" for coefficient in refinement.reference_coefficients)
    )
    print()
    print(
        "grid_points\tbranch_converged\troot_converged\titerations\t"
        "max_abs_residual\tmax_coefficient_error\tbeta_lambda_error\tcoefficients"
    )
    for item in refinement.points:
        coefficients = ",".join(
            f"{coefficient:.12g}" for coefficient in item.root.coefficients
        )
        print(
            f"{item.grid_points}\t"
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

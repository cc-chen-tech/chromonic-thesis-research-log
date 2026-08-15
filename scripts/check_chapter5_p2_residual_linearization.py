"""Check the Chapter 5 P2 linearization against the finite residual."""

from chromonic.chapter5_residual import diagnose_chapter5_p2_residual_linearization
from chromonic.linear_stability import solve_chapter5_critical_p2_d_rho
from chromonic.odf import axisymmetric_grid


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=64)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )

    print("chapter5_p2_residual_linearization")
    print("kernel_eigenvalue=lambda_2=-pi/32")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print()
    print(
        "case\td_rho\tsecond_moment\tanalytic_gain\t"
        "fd_update_gain\tresidual_coeff\tfd_residual_coeff\tgain_error"
    )
    for name, factor in (("below", 0.95), ("critical", 1.0), ("above", 1.05)):
        diagnostic = diagnose_chapter5_p2_residual_linearization(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=factor * critical.d_rho,
            lmax=lmax,
            azimuth_points=384,
            epsilon=1e-6,
        )
        print(
            f"{name}\t"
            f"{diagnostic.d_rho:.12g}\t"
            f"{diagnostic.second_length_moment:.12g}\t"
            f"{diagnostic.analytic_update_gain:.12g}\t"
            f"{diagnostic.finite_difference_update_gain:.12g}\t"
            f"{diagnostic.residual_jacobian_p2_coefficient:.12g}\t"
            f"{diagnostic.finite_difference_residual_coefficient:.12g}\t"
            f"{diagnostic.finite_difference_gain_error:.12g}"
        )


if __name__ == "__main__":
    main()

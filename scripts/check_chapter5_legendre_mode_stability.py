"""Check Chapter 5 Legendre-mode self-consistency gains at the P2 threshold."""

from chromonic.linear_stability import (
    diagnose_chapter5_legendre_mode_stability,
    solve_chapter5_critical_p2_d_rho,
)


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    ledger = diagnose_chapter5_legendre_mode_stability(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=critical.d_rho,
        lmax=lmax,
        degrees=(2, 4, 6, 8),
    )

    print("chapter5_legendre_mode_stability")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"second_length_moment={ledger.branch.second_length_moment:.12g}")
    print(f"leading_degree={ledger.leading_degree}")
    print(f"first_unstable_degree={ledger.first_unstable_degree}")
    print(f"all_higher_modes_stable={ledger.all_higher_modes_stable}")
    print()
    print(
        "degree\teigenfunction_family\tkernel_eigenvalue\t"
        "update_gain\tresidual_jacobian_coefficient\tis_unstable"
    )
    for point in ledger.points:
        print(
            f"{point.degree}\t"
            f"{point.eigenfunction_family}\t"
            f"{point.kernel_eigenvalue:.12g}\t"
            f"{point.update_gain:.12g}\t"
            f"{point.residual_jacobian_coefficient:.12g}\t"
            f"{point.is_unstable}"
        )


if __name__ == "__main__":
    main()

"""Print Chapter 5 isotropic-branch P2 gain diagnostics."""

from chromonic.linear_stability import (
    diagnose_chapter5_p2_linearized_update,
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    d_rho_values = (0.1, 0.4, 0.8, 4.0)

    print("chapter5_p2_isotropic_gain")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print()
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    print("critical_p2")
    print(f"d_rho={critical.d_rho:.12g}")
    print(f"alpha={critical.branch.alpha:.12g}")
    print(f"beta_lambda_1={critical.branch.beta_lambda_1:.12g}")
    print(f"H0={critical.branch.isotropic_field:.12g}")
    print(f"m1={critical.branch.mean_length:.12g}")
    print(f"m2={critical.branch.second_length_moment:.12g}")
    print(f"p2_gain={critical.branch.p2_gain:.12g}")
    print()
    initial_amplitude = 1e-3
    print("linearized_p2_update")
    print(f"initial_amplitude={initial_amplitude:.12g}")
    print("case\td_rho\tp2_gain\tupdated_amplitude\tgrows")
    for label, d_rho in (
        ("below", 0.95 * critical.d_rho),
        ("above", 1.05 * critical.d_rho),
    ):
        update = diagnose_chapter5_p2_linearized_update(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            initial_amplitude=initial_amplitude,
        )
        print(
            f"{label}\t"
            f"{update.branch.d_rho:.12g}\t"
            f"{update.growth_factor:.12g}\t"
            f"{update.updated_amplitude:.12g}\t"
            f"{update.grows}"
        )
    print()
    print("d_rho\talpha\tbeta_lambda_1\tH0\tm1\tm2\tp2_gain\tis_p2_unstable")
    for d_rho in d_rho_values:
        diagnostic = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
        )
        print(
            f"{diagnostic.d_rho:.12g}\t"
            f"{diagnostic.alpha:.12g}\t"
            f"{diagnostic.beta_lambda_1:.12g}\t"
            f"{diagnostic.isotropic_field:.12g}\t"
            f"{diagnostic.mean_length:.12g}\t"
            f"{diagnostic.second_length_moment:.12g}\t"
            f"{diagnostic.p2_gain:.12g}\t"
            f"{diagnostic.is_p2_unstable}"
        )


if __name__ == "__main__":
    main()

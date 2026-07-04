"""Print Chapter 5 isotropic-branch P2 gain diagnostics."""

from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch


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

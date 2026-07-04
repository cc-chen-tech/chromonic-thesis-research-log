"""Print Chapter 3 isotropic reproduction tables."""

from chromonic.isotropic import (
    derivative_identity,
    infinite_cutoff_average_length,
    rotation_distribution,
    stack_only_distribution,
    translation_distribution,
)


def print_stack_only_table() -> None:
    beta = 1.0
    total_molecules = 1000.0
    lmax = 500

    print("Chapter 3.1 stacking-only isotropic model")
    print(f"beta={beta}, total_molecules={total_molecules}, lmax={lmax}")
    print("J\taverage_length\tbenchmark\ttotal_aggregates\tlambda_1")

    for stacking_energy in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        dist = stack_only_distribution(total_molecules, beta, stacking_energy, lmax)
        benchmark = infinite_cutoff_average_length(beta, stacking_energy)
        print(
            f"{stacking_energy:.2f}\t"
            f"{dist.average_length:.8f}\t"
            f"{benchmark:.8f}\t"
            f"{dist.total_aggregates:.8f}\t"
            f"{dist.lambda_1:.8f}"
        )


def print_translation_table() -> None:
    beta = 1.0
    total_molecules = 1000.0
    theta = 0.1
    lmax = 500

    print()
    print("Chapter 3.2 stacking plus translation isotropic model")
    print(f"beta={beta}, theta={theta}, total_molecules={total_molecules}, lmax={lmax}")
    print("J\taverage_length\ttotal_aggregates\tlambda_1")

    for stacking_energy in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        dist = translation_distribution(total_molecules, beta, stacking_energy, theta, lmax)
        print(
            f"{stacking_energy:.2f}\t"
            f"{dist.average_length:.8f}\t"
            f"{dist.total_aggregates:.8f}\t"
            f"{dist.lambda_1:.8f}"
        )


def print_rotation_table() -> None:
    beta = 1.0
    total_molecules = 1000.0
    theta = 0.01
    gamma = 0.5
    lmax = 500

    print()
    print("Chapter 3.3 stacking plus translation plus rotation isotropic model")
    print(
        f"beta={beta}, theta={theta}, gamma={gamma}, "
        f"total_molecules={total_molecules}, lmax={lmax}"
    )
    print("J\taverage_length\ttotal_aggregates\tlambda_1")

    for stacking_energy in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        dist = rotation_distribution(total_molecules, beta, stacking_energy, theta, gamma, lmax)
        print(
            f"{stacking_energy:.2f}\t"
            f"{dist.average_length:.8f}\t"
            f"{dist.total_aggregates:.8f}\t"
            f"{dist.lambda_1:.8f}"
        )


def print_derivative_identity_table() -> None:
    beta = 1.0
    stacking_energy = 1.4
    total_molecules = 1000.0
    lmax = 500

    cases = [
        ("stack", {}),
        ("translation", {"theta": 0.1}),
        ("rotation", {"theta": 0.01, "gamma": 0.5}),
    ]

    print()
    print("Chapter 3 derivative identities, Eq. 3.112-3.114")
    print(f"beta={beta}, J={stacking_energy}, total_molecules={total_molecules}, lmax={lmax}")
    print("model\tleft\tright\tresidual\td(beta_lambda)/d beta\taverage_length")

    for model, kwargs in cases:
        identity = derivative_identity(
            model=model,
            beta=beta,
            stacking_energy=stacking_energy,
            total_molecules=total_molecules,
            lmax=lmax,
            **kwargs,
        )
        print(
            f"{model}\t"
            f"{identity.left_hand_side:.8f}\t"
            f"{identity.right_hand_side:.8f}\t"
            f"{identity.residual:.3e}\t"
            f"{identity.derivative_beta_lambda:.8f}\t"
            f"{identity.average_length:.8f}"
        )


def main() -> None:
    print_stack_only_table()
    print_translation_table()
    print_rotation_table()
    print_derivative_identity_table()


if __name__ == "__main__":
    main()

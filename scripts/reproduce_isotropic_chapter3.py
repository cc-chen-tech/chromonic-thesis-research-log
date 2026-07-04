"""Print Chapter 3 isotropic reproduction tables."""

from chromonic.isotropic import (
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


def main() -> None:
    print_stack_only_table()
    print_translation_table()
    print_rotation_table()


if __name__ == "__main__":
    main()

"""Print a small Chapter 3 stacking-only reproduction table."""

from chromonic.isotropic import (
    infinite_cutoff_average_length,
    stack_only_distribution,
)


def main() -> None:
    beta = 1.0
    total_molecules = 1000.0
    lmax = 500

    print("Chapter 3 stacking-only isotropic model")
    print(f"beta={beta}, total_molecules={total_molecules}, lmax={lmax}")
    print()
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


if __name__ == "__main__":
    main()

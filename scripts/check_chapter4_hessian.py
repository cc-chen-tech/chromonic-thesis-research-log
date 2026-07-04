"""Print a finite Chapter 4 bordered-Hessian check."""

import numpy as np

from chromonic.hessian import compare_hessian_checks
from chromonic.isotropic import (
    rotation_distribution,
    stack_only_distribution,
    translation_distribution,
)


def chapter3_distributions():
    return {
        "stack": stack_only_distribution(
            total_molecules=1000.0,
            beta=1.0,
            stacking_energy=1.4,
            lmax=10,
        ),
        "translation": translation_distribution(
            total_molecules=1000.0,
            beta=1.0,
            stacking_energy=1.4,
            theta=0.1,
            lmax=10,
        ),
        "rotation": rotation_distribution(
            total_molecules=1000.0,
            beta=1.0,
            stacking_energy=1.4,
            theta=0.01,
            gamma=0.5,
            lmax=10,
        ),
    }


def main() -> None:
    checks = compare_hessian_checks(chapter3_distributions())

    print("Chapter 4 finite bordered-Hessian check")
    print("beta=1, J=1.4, lmax=10")
    print()
    print("model\tis_minimum\tH3\tH_full\tmin_tangent_eigenvalue\tmax_tangent_eigenvalue")
    for name, check in checks.items():
        print(
            f"{name}\t{check.is_minimum}\t"
            f"{check.leading_minors[0]:.8e}\t{check.leading_minors[-1]:.8e}\t"
            f"{np.min(check.tangent_eigenvalues):.8e}\t{np.max(check.tangent_eigenvalues):.8e}"
        )


if __name__ == "__main__":
    main()

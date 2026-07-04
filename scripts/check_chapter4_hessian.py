"""Print a finite Chapter 4 bordered-Hessian check."""

import numpy as np

from chromonic.hessian import bordered_hessian_check
from chromonic.isotropic import translation_distribution


def main() -> None:
    dist = translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        theta=0.1,
        lmax=10,
    )
    check = bordered_hessian_check(dist)

    print("Chapter 4 finite bordered-Hessian check")
    print("model=translation, beta=1, J=1.4, theta=0.1, lmax=10")
    print(f"is_minimum={check.is_minimum}")
    print()
    print("leading_order\tleading_minor")
    for order, value in zip(check.leading_minor_orders, check.leading_minors):
        print(f"{order}\t{value:.8e}")
    print()
    print("min_tangent_eigenvalue\tmax_tangent_eigenvalue")
    print(f"{np.min(check.tangent_eigenvalues):.8e}\t{np.max(check.tangent_eigenvalues):.8e}")


if __name__ == "__main__":
    main()

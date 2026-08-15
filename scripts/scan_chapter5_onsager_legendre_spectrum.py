"""Scan Legendre eigenvalues of the Chapter 5 Onsager angular kernel."""

import numpy as np

from chromonic.odf import (
    axisymmetric_grid,
    onsager_kernel_matrix,
    onsager_legendre_eigenvalue,
)


def main() -> None:
    num_points = 128
    azimuth_points = 768
    degrees = (0, 2, 4, 6, 8)

    grid = axisymmetric_grid(num_points=num_points)
    matrix = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)

    print("chapter5_onsager_legendre_spectrum")
    print("normalization=half_range_apolar")
    print(f"num_points={num_points}")
    print(f"azimuth_points={azimuth_points}")
    print()
    print("degree\teigenvalue\tmax_numeric_residual")
    for degree in degrees:
        mode = np.polynomial.legendre.Legendre.basis(degree)(grid.nodes)
        action = np.sum(matrix * mode[None, :], axis=1)
        eigenvalue = onsager_legendre_eigenvalue(degree)
        residual = float(np.max(np.abs(action - eigenvalue * mode)))
        print(f"{degree}\t{eigenvalue:.12g}\t{residual:.12g}")


if __name__ == "__main__":
    main()

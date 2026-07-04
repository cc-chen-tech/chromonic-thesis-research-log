"""Print Chapter 5 ODF quadrature baseline checks."""

from chromonic.odf import (
    axisymmetric_grid,
    boltzmann_odf,
    integrate,
    legendre_p2,
    nematic_order_parameter,
    onsager_field,
    orientational_entropy,
    uniform_odf,
)


def main() -> None:
    grid = axisymmetric_grid(num_points=96)
    isotropic = uniform_odf(grid)
    aligned = boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes))

    print("Chapter 5 ODF baseline checks")
    print("grid=Gauss-Legendre, mu=cos(theta) in [0, 1], points=96")
    print()
    print("case\tnormalization\tnematic_order_S\torientational_entropy")
    for name, distribution in (("isotropic", isotropic), ("aligned_test", aligned)):
        print(
            f"{name}\t"
            f"{integrate(grid, distribution):.12f}\t"
            f"{nematic_order_parameter(grid, distribution):.12f}\t"
            f"{orientational_entropy(grid, distribution):.12f}"
        )

    print()
    print("case\tonsager_field_mean\tonsager_field_min\tonsager_field_max")
    for name, distribution in (("isotropic", isotropic), ("aligned_test", aligned)):
        field = onsager_field(grid, distribution, azimuth_points=192)
        print(
            f"{name}\t"
            f"{integrate(grid, field):.12f}\t"
            f"{field.min():.12f}\t"
            f"{field.max():.12f}"
        )


if __name__ == "__main__":
    main()

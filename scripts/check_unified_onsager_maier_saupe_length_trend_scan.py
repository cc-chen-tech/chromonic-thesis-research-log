"""Check the unified Onsager/Maier-Saupe length-trend scan."""

from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.unified_free_energy import (
    scan_unified_onsager_maier_saupe_length_trends,
)

import numpy as np


def main() -> None:
    grid = axisymmetric_grid(num_points=64)
    distribution = boltzmann_odf(grid, -3.0 * legendre_p2(grid.nodes))
    scan = scan_unified_onsager_maier_saupe_length_trends(
        grid=grid,
        distribution=distribution,
        lengths=np.array([1.0, 2.0, 4.0]),
        aggregate_densities=np.array([0.4, 0.2, 0.1]),
        beta=1.0,
        stacking_energy=1.4,
        cylinder_length_unit=1.0,
        cylinder_diameter=0.1,
        maier_saupe_strengths=(0.0, 0.25, 0.5, 1.0, 2.0),
        azimuth_points=192,
    )

    print("unified_onsager_maier_saupe_length_trend_scan")
    print(f"critical_maier_saupe_strength={scan.critical_maier_saupe_strength:.12g}")
    print(f"predicted_zero_strength={scan.predicted_zero_strength:.12g}")
    print(
        "crossover_bracket="
        f"({scan.crossover_bracket[0]:.12g}, {scan.crossover_bracket[1]:.12g})"
    )
    print(
        "minimum_scanned_strength_favoring_long_aggregates="
        f"{scan.minimum_scanned_strength_favoring_long_aggregates:.12g}"
    )
    print("U,excluded_slope,meanfield_slope,net_slope,trend,dominant")
    for index, strength in enumerate(scan.maier_saupe_strengths):
        print(
            f"{strength:.12g},"
            f"{scan.excluded_length_coefficients[index]:.12g},"
            f"{scan.meanfield_length_coefficients[index]:.12g},"
            f"{scan.net_length_coefficients[index]:.12g},"
            f"{scan.trend_labels[index]},"
            f"{scan.dominant_terms[index]}"
        )


if __name__ == "__main__":
    main()

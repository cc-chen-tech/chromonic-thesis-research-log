"""Check Chapter 6 arbitrary-orientation entropy between cylinder limits."""

from chromonic.chapter6_entropy import diagnose_chapter6_orientation_limit_ledger
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=72)
    ledger = diagnose_chapter6_orientation_limit_ledger(
        grid,
        kappa_values=(0.0, 4.0, 16.0, 320.0),
        number_density=1.3,
        cylinder_length=3.0,
        cylinder_diameter=0.2,
        azimuth_points=256,
    )

    print("chapter6_orientation_limit_ledger")
    print(f"limit_statement={ledger.limit_statement}")
    print(f"isotropic_pi_over_four_error={ledger.isotropic_pi_over_four_error:.12g}")
    print(f"aligned_excluded_volume_ratio={ledger.aligned_excluded_volume_ratio:.12g}")
    print(
        "excluded_volume_monotone_decreasing="
        f"{ledger.excluded_volume_monotone_decreasing}"
    )
    print(
        "orientational_entropy_monotone_increasing="
        f"{ledger.orientational_entropy_monotone_increasing}"
    )
    print()
    print(
        "kappa\tS\tangular_average\torientation_excluded_volume\t"
        "excluded_free_energy\torient_entropy_per_particle"
    )
    for point in ledger.points:
        print(
            f"{point.kappa:.12g}\t"
            f"{point.order_parameter:.12g}\t"
            f"{point.angular_excluded_volume_average:.12g}\t"
            f"{point.orientation_averaged_excluded_volume:.12g}\t"
            f"{point.excluded_volume_free_energy_density:.12g}\t"
            f"{point.orientational_entropy_per_particle:.12g}"
        )


if __name__ == "__main__":
    main()

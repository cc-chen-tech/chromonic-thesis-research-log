"""Replay near-critical k_N targets through Chapter 5 phase states."""

from chromonic.chapter5_residual import diagnose_chapter5_near_critical_kN_replay
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    replay = diagnose_chapter5_near_critical_kN_replay(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        nematic_fraction=0.5,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_near_critical_kN_replay")
    print(f"critical_d_rho={replay.source.source.branch.critical_d_rho:.12g}")
    print(
        "source_max_corrected_mu_residual="
        f"{replay.source.max_corrected_chemical_potential_residual:.12g}"
    )
    print(
        "max_replayed_mu_residual="
        f"{replay.max_replayed_chemical_potential_residual:.12g}"
    )
    print(f"max_replayed_pressure_residual={replay.max_replayed_pressure_residual:.12g}")
    print(
        "max_replayed_global_molecule_residual="
        f"{replay.max_replayed_global_molecule_residual:.12g}"
    )
    print()
    print(
        "reduced_distance\td_rho\tfractionation_ratio\tk_N_replayed\t"
        "mu_residual\tpressure_residual"
    )
    for point in replay.points:
        source = point.source.source
        print(
            f"{source.reduced_distance:.12g}\t"
            f"{source.d_rho:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.replayed_molecular_excess_coefficient:.12g}\t"
            f"{point.residual.max_chemical_potential_residual:.12g}\t"
            f"{point.residual.pressure_residual:.12g}"
        )


if __name__ == "__main__":
    main()

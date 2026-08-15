"""Print parent-binodal seed residuals for the activity-dependent stacking law."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
    diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
    diagnose_chapter5_landau_seeded_activity_stacking_response,
    diagnose_chapter5_landau_seeded_baseline_stacking_shift,
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
    diagnose_chapter5_landau_seeded_two_channel_kN_replay,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    beta = 1.0
    base_stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=base_stacking_energy,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)

    print("chapter5_landau_seeded_activity_parent_binodal_seed")
    print(f"seed_kind={seed.seed_kind}")
    print(
        "max_corrected_chemical_potential_residual="
        f"{seed.max_corrected_chemical_potential_residual:.12g}"
    )
    print(f"max_abs_pressure_residual={seed.max_abs_pressure_residual:.12g}")
    print(f"max_lever_rule_residual={seed.max_lever_rule_residual:.12g}")
    print(f"max_global_molecule_residual={seed.max_global_molecule_residual:.12g}")
    print()
    print(
        "reduced_distance\tactivity\tparent_molecule_density\t"
        "corrected_mu_gap\tpressure_residual\tlever_rule_residual"
    )
    for point in seed.points:
        print(
            f"{point.source.reduced_distance:.12g}\t"
            f"{point.activity:.12g}\t"
            f"{point.residual.parent_molecule_density:.12g}\t"
            f"{point.max_corrected_chemical_potential_residual:.12g}\t"
            f"{point.pressure_residual:.12g}\t"
            f"{point.max_lever_rule_residual:.12g}"
        )


if __name__ == "__main__":
    main()

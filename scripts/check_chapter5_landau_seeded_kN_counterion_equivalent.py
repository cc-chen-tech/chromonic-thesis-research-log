"""Translate the Chapter 5 Landau-seeded k_N activity slope to counterion units."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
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

    print("chapter5_landau_seeded_kN_counterion_equivalent")
    print(f"sign_convention={equivalent.sign_convention}")
    print(f"activity_slope={activity.activity_slope:.12g}")
    print(
        "effective_released_counterions_per_monomer="
        f"{equivalent.effective_released_counterions_per_monomer:.12g}"
    )
    print(f"charged_sites_per_monomer={equivalent.charged_sites_per_monomer:.12g}")
    print(f"isotropic_bound_fraction={equivalent.isotropic_bound_fraction:.12g}")
    print(
        "required_bound_fraction_drop_per_site="
        f"{equivalent.required_bound_fraction_drop_per_site:.12g}"
    )
    print(f"nematic_bound_fraction={equivalent.nematic_bound_fraction:.12g}")
    print(f"binding_constant_ratio={equivalent.binding_constant_ratio:.12g}")
    print(f"activity_slope_residual={equivalent.activity_slope_residual:.12g}")
    print(
        "baseline_nematic_linear_shift="
        f"{equivalent.baseline_nematic_linear_shift:.12g}"
    )
    print(
        "baseline_requires_separate_channel="
        f"{equivalent.baseline_requires_separate_channel}"
    )
    print(f"feasible={equivalent.feasible}")


if __name__ == "__main__":
    main()

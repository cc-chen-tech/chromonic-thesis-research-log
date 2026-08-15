"""Classify the nontrivial parent-binodal modal attempt boundary collapse."""

from chromonic.chapter5_residual import (
    calibrate_chapter5_cloud_shadow_osmotic_pressure_closure,
    diagnose_chapter5_parent_binodal_boundary_collapse,
    evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
)
from scan_chapter5_parent_binodal_modal_attempt import run_attempt


def main() -> None:
    root = run_attempt()
    diagnostic = diagnose_chapter5_parent_binodal_boundary_collapse(root)
    cloud = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(root)
    pressure_closure = calibrate_chapter5_cloud_shadow_osmotic_pressure_closure(
        cloud,
        offset_phase="cloud",
    )

    print("chapter5_parent_binodal_boundary_collapse")
    print(f"classification={diagnostic.classification}")
    print(f"recommended_next_problem={diagnostic.recommended_next_problem}")
    print(f"majority_phase={diagnostic.majority_phase}")
    print(f"minority_phase={diagnostic.minority_phase}")
    print(f"nematic_fraction={diagnostic.nematic_fraction:.12g}")
    print(
        "distance_to_nearest_boundary="
        f"{diagnostic.distance_to_nearest_boundary:.12g}"
    )
    print(f"boundary_hit={diagnostic.boundary_hit}")
    print(f"chemical_potential_closed={diagnostic.chemical_potential_closed}")
    print(f"pressure_closed={diagnostic.pressure_closed}")
    print(f"lever_rule_closed={diagnostic.lever_rule_closed}")
    print(f"modal_stationarity_closed={diagnostic.modal_stationarity_closed}")
    print(
        "max_chemical_potential_residual="
        f"{diagnostic.max_chemical_potential_residual:.12g}"
    )
    print(f"pressure_residual={diagnostic.pressure_residual:.12g}")
    print(f"max_lever_rule_residual={diagnostic.max_lever_rule_residual:.12g}")
    print(f"max_stationarity_residual={diagnostic.max_stationarity_residual:.12g}")
    print(f"max_abs_residual={diagnostic.max_abs_residual:.12g}")
    print("chapter5_cloud_shadow_boundary_residual")
    print(f"problem={cloud.problem}")
    print(f"residual_kind={cloud.residual_kind}")
    print(f"cloud_phase={cloud.cloud_phase}")
    print(f"shadow_phase={cloud.shadow_phase}")
    print(
        "cloud_fraction_at_parent_boundary="
        f"{cloud.cloud_fraction_at_parent_boundary:.12g}"
    )
    print(
        "shadow_fraction_at_parent_boundary="
        f"{cloud.shadow_fraction_at_parent_boundary:.12g}"
    )
    print(f"cloud_mean_length={cloud.cloud_mean_length:.12g}")
    print(f"shadow_mean_length={cloud.shadow_mean_length:.12g}")
    print(f"fractionation_ratio_shadow_over_cloud={cloud.fractionation_ratio:.12g}")
    print(f"cloud_total_molecule_density={cloud.cloud_total_molecule_density:.12g}")
    print(f"shadow_total_molecule_density={cloud.shadow_total_molecule_density:.12g}")
    print(
        "max_cloud_shadow_chemical_potential_residual="
        f"{cloud.max_chemical_potential_residual:.12g}"
    )
    print(f"cloud_shadow_pressure_residual={cloud.pressure_residual:.12g}")
    print(f"cloud_shadow_max_abs_residual={cloud.max_abs_residual:.12g}")
    print(
        "max_parent_cloud_distribution_residual="
        f"{cloud.max_parent_cloud_distribution_residual:.12g}"
    )
    print("chapter5_cloud_shadow_osmotic_pressure_closure")
    print(f"offset_phase={pressure_closure.offset_phase}")
    print(f"offset_phase_name={pressure_closure.offset_phase_name}")
    print(f"untouched_phase_name={pressure_closure.untouched_phase_name}")
    print(
        "pressure_sign_convention="
        f"{pressure_closure.pressure_sign_convention}"
    )
    print(
        "required_osmotic_offset_free_energy_density="
        f"{pressure_closure.required_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "corrected_pressure_residual="
        f"{pressure_closure.corrected_pressure_residual:.12g}"
    )
    print(
        "max_corrected_chemical_potential_residual="
        f"{pressure_closure.max_corrected_chemical_potential_residual:.12g}"
    )
    print(
        "max_corrected_cloud_shadow_residual="
        f"{pressure_closure.max_corrected_cloud_shadow_residual:.12g}"
    )
    print(f"interpretation={pressure_closure.interpretation}")


if __name__ == "__main__":
    main()

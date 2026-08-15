"""Replay the unified order-coupled reservoir on the Chapter 5 cloud limit."""

from chromonic.chapter5_residual import (
    evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
    replay_chapter5_cloud_shadow_unified_reservoir,
)
from chromonic.unified_free_energy import (
    diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
)
from scan_chapter5_parent_binodal_modal_attempt import run_attempt


def main() -> None:
    root = run_attempt()
    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(root)
    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=residual.pressure_residual,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    replay = replay_chapter5_cloud_shadow_unified_reservoir(
        residual,
        reservoir,
    )

    print("chapter5_cloud_shadow_unified_reservoir_replay")
    print(f"problem={residual.problem}")
    print(f"cloud_phase={residual.cloud_phase}")
    print(f"shadow_phase={residual.shadow_phase}")
    print(f"cloud_shadow_pressure_residual={residual.pressure_residual:.12g}")
    print(
        "max_cloud_shadow_chemical_potential_residual="
        f"{residual.max_chemical_potential_residual:.12g}"
    )
    print(f"binding_law={replay.binding_law}")
    print(
        "isotropic_binding_constant="
        f"{reservoir.langmuir.isotropic_binding_constant:.12g}"
    )
    print(
        "required_nematic_binding_multiplier="
        f"{reservoir.langmuir.required_nematic_binding_multiplier:.12g}"
    )
    print(f"order_parameter_gap={reservoir.order_parameter_gap:.12g}")
    print(f"required_order_coupling={replay.required_order_coupling:.12g}")
    print(
        "applied_osmotic_offset_free_energy_density="
        f"{replay.applied_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "corrected_pressure_residual="
        f"{replay.corrected_pressure_residual:.12g}"
    )
    print(
        "max_corrected_chemical_potential_residual="
        f"{replay.max_corrected_chemical_potential_residual:.12g}"
    )
    print(
        "max_corrected_cloud_shadow_residual="
        f"{replay.max_corrected_cloud_shadow_residual:.12g}"
    )
    print(f"pressure_target_closed={replay.pressure_target_closed}")
    print(f"chemical_potentials_preserved={replay.chemical_potentials_preserved}")
    print(
        "compatible_with_pressure_only_target="
        f"{replay.compatible_with_pressure_only_target}"
    )
    print(f"next_derivation_target={replay.next_derivation_target}")


if __name__ == "__main__":
    main()

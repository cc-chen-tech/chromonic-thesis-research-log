"""Check the standard-state target for reduced-Landau required k_N."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_reduced_landau_kN_standard_state_target,
    diagnose_chapter5_reduced_landau_low_order_coexistence_root,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    target = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )

    print("chapter5_reduced_landau_kN_standard_state_target")
    print(f"mechanism_kind={target.mechanism_kind}")
    print(f"free_energy_form={target.free_energy_form}")
    print(f"required_nematic_linear_shift={target.required_nematic_linear_shift:.12g}")
    print(f"required_standard_state_shift={target.required_standard_state_shift:.12g}")
    print(f"free_energy_density={target.free_energy_density:.12g}")
    print(f"pressure_shift={target.pressure_shift:.12g}")
    print(f"max_replayed_residual={target.max_replayed_residual:.12g}")
    print(
        "baseline_channel_is_pressure_neutral="
        f"{target.baseline_channel_is_pressure_neutral}"
    )
    print(
        "first_chemical_potential_shift="
        f"{target.chemical_potential_shifts[0]:.12g}"
    )
    print(
        "last_chemical_potential_shift="
        f"{target.chemical_potential_shifts[-1]:.12g}"
    )


if __name__ == "__main__":
    main()

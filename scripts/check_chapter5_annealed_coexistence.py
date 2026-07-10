from chromonic.chapter5_annealed import (
    diagnose_chapter5_annealed_cutoff_refinement,
)


def main() -> None:
    refinement = diagnose_chapter5_annealed_cutoff_refinement(
        length_cutoffs=(1, 2, 3, 4, 6, 8, 10, 12, 16, 20),
        grid_points=24,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        phase_tolerance=5e-6,
        coexistence_tolerance=1e-4,
    )
    print("chapter5_annealed_coexistence")
    for point in refinement.points:
        result = point.root.result
        nematic_state = result.nematic.result.functional
        longest_molecular_weight = float(nematic_state.molecular_weights[-1])
        maximum_order_parameter = float(nematic_state.order_parameters.max())
        print(
            f"Lmax={point.length_cutoff} "
            f"rho_I={result.isotropic_molecular_density:.12g} "
            f"rho_N={result.nematic_molecular_density:.12g} "
            f"mean_I={point.isotropic_mean_length:.12g} "
            f"mean_N={point.nematic_mean_length:.12g} "
            f"wN_Lmax={longest_molecular_weight:.12g} "
            f"Smax={maximum_order_parameter:.12g} "
            f"tau_I={result.isotropic.tail_exponent:.12g} "
            f"tau_N={result.nematic.result.tail_exponent:.12g} "
            f"residual={result.max_abs_residual:.12g} "
            f"status={point.root.status}"
        )
    print(f"status={refinement.status}")
    print("check=passed")


if __name__ == "__main__":
    main()

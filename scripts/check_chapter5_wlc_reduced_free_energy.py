#!/usr/bin/env python3
"""Reproduce the finite-amplitude annealed-WLC reduction."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    evaluate_chapter5_wlc_free_energy,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_reduced_free_energy import (
    find_chapter5_wlc_profile_stationary_points,
    scan_chapter5_wlc_reduced_profile,
    solve_chapter5_wlc_constrained_amplitude,
)


def main() -> None:
    basis = even_legendre_wlc_basis(12, 96)
    lengths = np.arange(1, 4, dtype=float)
    coexistence = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=lengths,
        initial_isotropic_molecular_density=3.1,
        initial_nematic_molecular_density=4.3,
        initial_field_coefficients=np.array(
            [-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-9,
        coexistence_tolerance=1e-7,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        azimuth_points=96,
    )
    result = coexistence.result
    full_nematic = result.nematic.result
    isotropic = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=result.isotropic_molecular_density,
        amplitude=0.0,
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=-np.log(result.isotropic.geometric_ratio),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-11,
    )
    nematic = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=lengths,
        molecular_density=result.nematic_molecular_density,
        amplitude=full_nematic.state.field_coefficients[0],
        initial_stable_field_coefficients=(
            full_nematic.state.field_coefficients[1:]
        ),
        initial_lambda_effective=full_nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-11,
    )
    profile = scan_chapter5_wlc_reduced_profile(
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        amplitudes=np.linspace(0.0, -2.0, 21),
        initial_stable_field_coefficients=np.zeros(5),
        initial_lambda_effective=2.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    stationary = find_chapter5_wlc_profile_stationary_points(
        profile=profile,
        basis=basis,
        lengths=lengths,
        molecular_density=4.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        stable_tolerance=1e-10,
        p2_tolerance=1e-9,
        max_iterations=60,
    )
    full_nematic_ledger = evaluate_chapter5_wlc_free_energy(
        full_nematic.state, 1.0, 0.0, 1.0
    )
    isotropic_mean = (
        result.isotropic.functional.molecular_density
        / result.isotropic.functional.aggregate_density
    )
    quantities = {
        "rho_I": result.isotropic_molecular_density,
        "rho_N": result.nematic_molecular_density,
        "mean_I": isotropic_mean,
        "mean_N": full_nematic.state.mean_length,
        "S_N": full_nematic.state.total_order_parameter,
        "multiplier_residual": result.multiplier_residual,
        "pressure_residual": result.pressure_residual,
        "isotropic_stable_residual": isotropic.stable_residual_norm,
        "nematic_stable_residual": nematic.stable_residual_norm,
        "isotropic_p2_residual": isotropic.p2_residual,
        "nematic_p2_residual": nematic.p2_residual,
        "isotropic_legendre_correction": (
            isotropic.reduced_free_energy.legendre_correction
        ),
        "nematic_legendre_correction": (
            nematic.reduced_free_energy.legendre_correction
        ),
        "nematic_free_energy_difference": (
            nematic.reduced_free_energy.free_energy_density
            - full_nematic_ledger.free_energy_density
        ),
        "nematic_order_difference": (
            nematic.phase.state.total_order_parameter
            - full_nematic.state.total_order_parameter
        ),
        "nematic_mean_length_difference": (
            nematic.phase.state.mean_length - full_nematic.state.mean_length
        ),
        "isotropic_physical_multiplier_difference": (
            isotropic.phase.physical_lambda
            - result.isotropic.beta_lambda_1
        ),
        "nematic_physical_multiplier_difference": (
            nematic.phase.physical_lambda
            - full_nematic.physical_lambda
        ),
    }
    for key, value in quantities.items():
        print(f"{key}={value:.12g}")
    print(
        "stationary_amplitudes="
        + ",".join(f"{point.amplitude:.12g}" for point in stationary)
    )

    failure = not (
        coexistence.converged
        and isotropic.converged
        and nematic.converged
        and profile.converged
        and len(stationary) == 2
        and abs(stationary[0].amplitude) < 1e-10
        and abs(stationary[1].amplitude + 1.54236342) < 3e-7
        and abs(result.multiplier_residual) < 1e-7
        and abs(result.pressure_residual) < 1e-7
        and isotropic.stable_residual_norm < 1e-9
        and nematic.stable_residual_norm < 1e-9
        and abs(isotropic.p2_residual) < 1e-9
        and abs(nematic.p2_residual) < 1e-9
        and abs(isotropic.reduced_free_energy.legendre_correction) < 1e-9
        and abs(nematic.reduced_free_energy.legendre_correction) < 2e-8
        and abs(quantities["nematic_free_energy_difference"]) < 2e-8
        and abs(quantities["nematic_order_difference"]) < 1e-9
        and abs(quantities["nematic_mean_length_difference"]) < 1e-9
        and abs(quantities["isotropic_physical_multiplier_difference"]) < 1e-9
        and abs(quantities["nematic_physical_multiplier_difference"]) < 1e-9
    )
    if failure:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

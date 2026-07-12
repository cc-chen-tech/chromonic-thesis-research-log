#!/usr/bin/env python3
"""Reproduce finite-amplitude annealed-WLC fractionation identities."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_finite_fractionation import (
    evaluate_chapter5_wlc_coexistence_fractionation,
    evaluate_chapter5_wlc_fractionation_tangent,
)
from chromonic.chapter5_wlc_reduced_free_energy import (
    solve_chapter5_wlc_constrained_amplitude,
)


def main() -> None:
    basis = even_legendre_wlc_basis(12, 96)
    local_lengths = np.arange(1, 4, dtype=float)
    constrained = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=local_lengths,
        molecular_density=4.3,
        amplitude=-1.3,
        initial_stable_field_coefficients=np.array(
            [-0.12, -0.025, -0.006, -0.0015, -0.0003]
        ),
        initial_lambda_effective=2.3,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-11,
        max_iterations=60,
    )
    tangent = evaluate_chapter5_wlc_fractionation_tangent(
        constrained=constrained,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        finite_difference_step=1e-5,
    )
    print(f"tangent_amplitude={tangent.amplitude:.12g}")
    print(
        "field_derivatives="
        + ",".join(f"{value:.12g}" for value in tangent.field_derivatives)
    )
    print(
        "strengthening_log_population_derivatives="
        + ",".join(
            f"{value:.12g}"
            for value in tangent.strengthening_log_population_derivatives
        )
    )
    print(
        f"lambda_derivative={tangent.lambda_effective_derivative:.12g} "
        f"lambda_mass_identity={tangent.mass_identity_lambda_derivative:.12g}"
    )
    print(
        f"mean_log_length_derivative={tangent.mean_log_length_derivative:.12g} "
        "mean_covariance_identity="
        f"{tangent.covariance_mean_log_length_derivative:.12g}"
    )
    print(
        f"differentiated_residual_norm={tangent.differentiated_residual_norm:.12g} "
        f"mass_derivative_residual={tangent.mass_derivative_residual:.12g}"
    )

    lengths = np.arange(1, 21, dtype=float)
    coexistence = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=lengths,
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, -0.1, -0.02, -0.004, -0.001, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        azimuth_points=96,
    )
    law = evaluate_chapter5_wlc_coexistence_fractionation(coexistence)
    result = coexistence.result
    print(
        f"rho_I={result.isotropic_molecular_density:.12g} "
        f"rho_N={result.nematic_molecular_density:.12g} "
        f"mean_I={law.isotropic_mean_length:.12g} "
        f"mean_N={law.nematic_mean_length:.12g} "
        f"mean_ratio={law.mean_length_ratio:.12g}"
    )
    print(
        f"last_depleted_length={law.last_depleted_length:.12g} "
        f"first_enriched_length={law.first_enriched_length:.12g}"
    )
    print(
        f"tail_I={law.isotropic_tail_exponent:.12g} "
        f"tail_N={law.nematic_tail_exponent:.12g} "
        f"relative_tail={law.relative_tail_exponent:.12g}"
    )
    print(
        f"multiplier_residual={law.physical_multiplier_residual:.12g} "
        f"ratio_reconstruction_error={law.max_abs_reconstruction_error:.12g}"
    )
    print("l orientation density_penalty multiplier log_ratio")
    for index, length in enumerate(lengths):
        print(
            f"{length:.0f} "
            f"{law.orientation_log_partition_advantage[index]:.12g} "
            f"{law.constant_field_density_penalty[index]:.12g} "
            f"{law.physical_multiplier_mismatch[index]:.12g} "
            f"{law.log_density_ratios[index]:.12g}"
        )
    terminal_slopes = np.diff(law.log_density_ratios[-6:])
    terminal_slope_error = float(
        np.max(np.abs(terminal_slopes - law.relative_tail_exponent))
    )
    print(f"terminal_slope_error={terminal_slope_error:.12g}")

    failure = not (
        constrained.converged
        and tangent.differentiated_residual_norm < 1e-8
        and abs(tangent.mass_derivative_residual) < 1e-8
        and abs(
            tangent.lambda_effective_derivative
            - tangent.mass_identity_lambda_derivative
        ) < 2e-7
        and abs(
            tangent.mean_log_length_derivative
            - tangent.covariance_mean_log_length_derivative
        ) < 2e-7
        and tangent.response_per_monomer_monotone
        and coexistence.converged
        and law.tails_normalizable
        and law.relative_tail_exponent > 0.0
        and law.last_depleted_length == 3.0
        and law.first_enriched_length == 4.0
        and law.mean_length_ratio > 1.0
        and law.max_abs_reconstruction_error < 1e-10
        and terminal_slope_error < 2e-4
    )
    if failure:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

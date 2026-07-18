#!/usr/bin/env python3
"""Check the exact-in-length finite-amplitude WLC common-tangent reduction."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter5_wlc_infinite_reduced import (
    evaluate_chapter5_wlc_common_tangent,
    solve_chapter5_wlc_infinite_constrained_amplitude,
)


def main() -> None:
    basis = even_legendre_wlc_basis(12, 96)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=96,
    )
    if not finite.converged:
        raise SystemExit("check=failed: finite seed")
    seed = finite.result.nematic.result
    infinite = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=seed.state.field_coefficients,
        initial_lambda_effective=seed.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=80,
        coexistence_max_iterations=100,
    )
    if not infinite.converged:
        raise SystemExit("check=failed: infinite coexistence")
    coexistence = infinite.result
    phase = coexistence.nematic.result
    common = evaluate_chapter5_wlc_common_tangent(
        basis=basis,
        isotropic_molecular_density=coexistence.isotropic_molecular_density,
        nematic_molecular_density=coexistence.nematic_molecular_density,
        nematic_amplitude=phase.state.field_coefficients[0],
        initial_stable_field_coefficients=phase.state.field_coefficients[1:],
        initial_lambda_effective=phase.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        stable_tolerance=1e-11,
        stable_max_iterations=80,
    )

    step = 1e-4
    profile_values = []
    for amplitude in (
        phase.state.field_coefficients[0] - step,
        phase.state.field_coefficients[0] + step,
    ):
        point = solve_chapter5_wlc_infinite_constrained_amplitude(
            basis=basis,
            molecular_density=coexistence.nematic_molecular_density,
            amplitude=amplitude,
            initial_stable_field_coefficients=phase.state.field_coefficients[1:],
            initial_lambda_effective=phase.lambda_effective,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
            tolerance=1e-11,
            max_iterations=80,
        )
        if not point.converged:
            raise SystemExit("check=failed: reduced derivative stencil")
        profile_values.append(point.reduced_free_energy.free_energy_density)
    derivative = float((profile_values[1] - profile_values[0]) / (2.0 * step))

    quantities = {
        "rho_I": coexistence.isotropic_molecular_density,
        "rho_N": coexistence.nematic_molecular_density,
        "amplitude": phase.state.field_coefficients[0],
        "stable_residual": common.nematic.stable_residual_norm,
        "stable_jacobian_min_singular_value": (
            common.nematic.stable_jacobian_min_singular_value
        ),
        "stable_jacobian_condition_number": (
            common.nematic.stable_jacobian_condition_number
        ),
        "constrained_p2_mode_response": (
            common.nematic.constrained_p2_mode_response
        ),
        "p2_residual": common.amplitude_stationarity_residual,
        "multiplier_residual": common.multiplier_residual,
        "pressure_residual": common.pressure_residual,
        "tangent_residual": common.tangent_residual,
        "profile_derivative": derivative,
        "tail_I": common.isotropic.tail_exponent,
        "tail_N": common.nematic.phase.state.spectral_population.tail_exponent,
    }
    for name, value in quantities.items():
        print(f"{name}={value:.12g}")

    gates = {
        "constrained_modes_closed": (
            common.nematic.converged
            and common.nematic.stable_residual_norm < 1e-10
        ),
        "stable_jacobian_invertible": (
            common.nematic.stable_jacobian_min_singular_value > 1e-6
            and common.nematic.stable_jacobian_condition_number < 1e8
        ),
        "constrained_p2_response_nonzero": (
            abs(common.nematic.constrained_p2_mode_response) > 1e-4
        ),
        "amplitude_stationary": (
            abs(common.amplitude_stationarity_residual) < 2e-9
            and abs(derivative) < 2e-5
        ),
        "multiplier_equal": abs(common.multiplier_residual) < 2e-9,
        "pressure_equal": abs(common.pressure_residual) < 2e-9,
        "common_tangent_closed": abs(common.tangent_residual) < 3e-9,
        "tails_normalizable": common.tails_normalizable,
    }
    for name, passed in gates.items():
        print(f"{name}={str(passed).lower()}")
    if not all(gates.values()):
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

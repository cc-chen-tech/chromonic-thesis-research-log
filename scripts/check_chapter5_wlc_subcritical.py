#!/usr/bin/env python3
"""Reproduce the exact subcritical annealed-WLC P2 amplitude law."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_phase_residual,
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_bifurcation import (
    evaluate_chapter5_wlc_bifurcation,
    solve_chapter5_wlc_finite_spinodal,
)
from chromonic.chapter5_wlc_subcritical import (
    evaluate_chapter5_wlc_finite_subcritical,
    evaluate_chapter5_wlc_subcritical_spinodal,
    wlc_third_order_time_integral,
)


def _derivative_errors() -> tuple[float, float]:
    basis = even_legendre_wlc_basis(8, 192)
    lengths = np.array([1.0, 3.0, 10.0])
    step = 2e-3
    log_partitions = []
    for multiple in (2.0, 1.0, -1.0, -2.0):
        log_partitions.append(
            evaluate_chapter5_wlc_propagator(
                basis=basis,
                lengths=lengths,
                field_coefficients=np.array(
                    [multiple * step, 0.0, 0.0, 0.0]
                ),
                persistence_length=10.0,
            ).log_partition_factors
        )
    numerical_third = (
        log_partitions[0]
        - 2.0 * log_partitions[1]
        + 2.0 * log_partitions[2]
        - log_partitions[3]
    ) / (2.0 * step**3)
    analytic_third = (
        -6.0
        * basis.gaunt_tensors[1, 1, 1]
        * wlc_third_order_time_integral(lengths, 2, 10.0)
    )
    partition_error = float(
        np.max(np.abs(numerical_third / analytic_third - 1.0))
    )

    spinodal = solve_chapter5_wlc_finite_spinodal(160, 1.0, 0.0, 1.0, 10.0)
    bifurcation = evaluate_chapter5_wlc_bifurcation(
        spinodal.molecular_density,
        160,
        1.0,
        0.0,
        1.0,
        10.0,
        (2, 4, 6, 8),
    )
    finite = evaluate_chapter5_wlc_finite_subcritical(bifurcation)
    field_step = 2e-4
    residuals = []
    for value in (field_step, 0.0, -field_step):
        residuals.append(
            evaluate_chapter5_wlc_phase_residual(
                basis=basis,
                lengths=np.arange(1, 161, dtype=float),
                molecular_density=spinodal.molecular_density,
                field_coefficients=np.array([value, 0.0, 0.0, 0.0]),
                lambda_effective=bifurcation.lambda_effective,
                beta=1.0,
                stacking_energy=0.0,
                excluded_volume_scale=1.0,
                persistence_length=10.0,
            ).field_residuals[0]
        )
    numerical_second = (
        residuals[0] - 2.0 * residuals[1] + residuals[2]
    ) / field_step**2
    residual_error = float(
        abs(
            numerical_second
            / (2.0 * finite.cubic_residual_coefficient)
            - 1.0
        )
    )
    return partition_error, residual_error


def main() -> None:
    print("lp rho_c B gain_prime field_slope order_slope field_below_spinodal")
    failure = False
    for persistence_length in (3.0, 10.0, 30.0, 100.0):
        state = evaluate_chapter5_wlc_subcritical_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        field_below = -1e-3 * state.field_density_slope
        print(
            f"{persistence_length:.12g} "
            f"{state.spinodal.molecular_density:.12g} "
            f"{state.cubic_residual_coefficient:.12g} "
            f"{state.gain_density_derivative:.12g} "
            f"{state.field_density_slope:.12g} "
            f"{state.order_density_slope:.12g} "
            f"{field_below:.12g}"
        )
        failure = failure or not (
            state.cubic_residual_coefficient > 0.0
            and state.gain_density_derivative > 0.0
            and field_below < 0.0
        )
    partition_error, residual_error = _derivative_errors()
    print(f"partition_third_derivative_relative_error={partition_error:.12g}")
    print(f"residual_second_derivative_relative_error={residual_error:.12g}")
    failure = failure or partition_error > 3e-4 or residual_error > 3e-4
    if failure:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

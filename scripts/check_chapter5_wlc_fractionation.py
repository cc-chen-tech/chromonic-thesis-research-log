#!/usr/bin/env python3
"""Reproduce the weak-order annealed-WLC length-fractionation law."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_fractionation import (
    chapter5_wlc_rigid_fractionation_coefficient,
    evaluate_chapter5_wlc_finite_fractionation,
    evaluate_chapter5_wlc_infinite_fractionation,
    solve_chapter5_wlc_imposed_field_mass,
)


def _full_propagator_check() -> tuple[float, float]:
    basis = even_legendre_wlc_basis(8, 160)
    lengths = np.arange(1, 121, dtype=float)
    molecular_density = 2.0
    reference = evaluate_chapter5_wlc_finite_fractionation(
        lengths=lengths,
        aggregate_densities=0.5**lengths,
        angular_degree=2,
        persistence_length=10.0,
    )
    amplitude = 2e-3
    states = []
    for field_value in (amplitude, -amplitude, 0.0):
        states.append(
            solve_chapter5_wlc_imposed_field_mass(
                basis=basis,
                lengths=lengths,
                molecular_density=molecular_density,
                field_coefficients=np.array(
                    [field_value, 0.0, 0.0, 0.0],
                    dtype=float,
                ),
                beta=1.0,
                stacking_energy=0.0,
                persistence_length=10.0,
            )
        )
    plus, minus, zero = states
    measured = (
        0.5 * (plus.mean_length + minus.mean_length) / zero.mean_length - 1.0
    ) / amplitude**2
    relative_error = abs(
        measured / reference.mean_length_field_coefficient - 1.0
    )
    mass_error = max(
        abs(state.molecular_density_residual) for state in states
    )
    return float(relative_error), float(mass_error)


def main() -> None:
    print(
        "ratio lp mean chi_bar C_w A_frac last_depleted first_enriched "
        "relative_mass_shift_residual"
    )
    maximum_mass_shift = 0.0
    minimum_order_coefficient = np.inf
    for ratio in (0.2, 0.5, 0.8, 0.95, 0.99):
        lengths = np.arange(1, 161, dtype=float)
        densities = ratio**lengths
        for persistence_length in (3.0, 10.0, 100.0):
            finite = evaluate_chapter5_wlc_finite_fractionation(
                lengths=lengths,
                aggregate_densities=densities,
                angular_degree=2,
                persistence_length=persistence_length,
            )
            infinite = evaluate_chapter5_wlc_infinite_fractionation(
                geometric_ratio=ratio,
                angular_degree=2,
                persistence_length=persistence_length,
            )
            relative_mass_shift = abs(
                finite.molecular_mass_shift_residual
                / finite.molecular_density
            )
            maximum_mass_shift = max(
                maximum_mass_shift,
                relative_mass_shift,
            )
            minimum_order_coefficient = min(
                minimum_order_coefficient,
                infinite.mean_length_order_coefficient,
            )
            print(
                f"{ratio:.12g} {persistence_length:.12g} "
                f"{infinite.mean_length:.12g} "
                f"{infinite.effective_susceptibility:.12g} "
                f"{infinite.mean_length_field_coefficient:.12g} "
                f"{infinite.mean_length_order_coefficient:.12g} "
                f"{finite.last_depleted_length:.12g} "
                f"{finite.first_enriched_length:.12g} "
                f"{relative_mass_shift:.12g}"
            )

    print("mean rigid_C_w rigid_A_frac")
    for mean_length in (1.5, 2.0, 5.0, 20.0, 100.0):
        rigid = chapter5_wlc_rigid_fractionation_coefficient(mean_length)
        print(
            f"{mean_length:.12g} "
            f"{rigid.mean_length_field_coefficient:.12g} "
            f"{rigid.mean_length_order_coefficient:.12g}"
        )

    full_error, full_mass_error = _full_propagator_check()
    flexible_limit = evaluate_chapter5_wlc_infinite_fractionation(
        geometric_ratio=1.0 - 1e-9,
        angular_degree=2,
        persistence_length=10.0,
    )
    print(f"maximum_relative_mass_shift_residual={maximum_mass_shift:.12g}")
    print(f"minimum_A_frac={minimum_order_coefficient:.12g}")
    print(f"full_propagator_relative_error={full_error:.12g}")
    print(f"full_propagator_mass_error={full_mass_error:.12g}")
    print(
        "long_chain_A_frac="
        f"{flexible_limit.mean_length_order_coefficient:.12g}"
    )
    failures = (
        maximum_mass_shift > 2e-10
        or minimum_order_coefficient <= 0.0
        or full_error > 2e-4
        or full_mass_error > 2e-12
        or abs(flexible_limit.mean_length_order_coefficient - 0.625) > 2e-7
    )
    if failures:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce the analytic annealed-WLC Chapter 5 bifurcation laws."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_phase_residual,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_bifurcation import (
    chapter5_wlc_high_stiffness_spinodal,
    chapter5_wlc_long_chain_spinodal_limit,
    chapter5_wlc_rigid_spinodal,
    evaluate_chapter5_wlc_bifurcation,
    solve_chapter5_wlc_finite_spinodal,
    solve_chapter5_wlc_infinite_spinodal,
)


def _jacobian_check() -> tuple[float, float, float]:
    basis = even_legendre_wlc_basis(8, 160)
    spinodal = solve_chapter5_wlc_finite_spinodal(
        length_cutoff=160,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    spectrum = evaluate_chapter5_wlc_bifurcation(
        molecular_density=spinodal.molecular_density,
        length_cutoff=160,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_degrees=(2, 4, 6, 8),
    )
    step = 1e-6
    columns = []
    mass_derivatives = []
    lengths = np.arange(1, 161, dtype=float)
    for mode in range(4):
        plus_field = np.zeros(4)
        minus_field = np.zeros(4)
        plus_field[mode] = step
        minus_field[mode] = -step
        plus = evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=lengths,
            molecular_density=spinodal.molecular_density,
            field_coefficients=plus_field,
            lambda_effective=spectrum.lambda_effective,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )
        minus = evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=lengths,
            molecular_density=spinodal.molecular_density,
            field_coefficients=minus_field,
            lambda_effective=spectrum.lambda_effective,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )
        columns.append(
            (plus.field_residuals - minus.field_residuals) / (2.0 * step)
        )
        mass_derivatives.append(
            (plus.relative_mass_residual - minus.relative_mass_residual)
            / (2.0 * step)
        )
    jacobian = np.column_stack(columns)
    diagonal_error = float(
        np.max(
            np.abs(
                np.diag(jacobian) - spectrum.modal_residual_eigenvalues
            )
        )
    )
    off_diagonal = jacobian - np.diag(np.diag(jacobian))
    return (
        diagonal_error,
        float(np.max(np.abs(off_diagonal))),
        float(np.max(np.abs(mass_derivatives))),
    )


def main() -> None:
    rigid = chapter5_wlc_rigid_spinodal(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    print(
        "lp rho_spinodal ratio mean_length chi_bar p2_gain "
        "rho_high_stiffness relative_asymptotic_error leading_degree"
    )
    for persistence_length in (3.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0):
        spinodal = solve_chapter5_wlc_infinite_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        high_stiffness = chapter5_wlc_high_stiffness_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        spectrum = evaluate_chapter5_wlc_bifurcation(
            molecular_density=spinodal.molecular_density,
            length_cutoff=160,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
            angular_degrees=(2, 4, 6, 8),
        )
        relative_error = (
            high_stiffness - spinodal.molecular_density
        ) / spinodal.molecular_density
        print(
            f"{persistence_length:.12g} "
            f"{spinodal.molecular_density:.12g} "
            f"{spinodal.geometric_ratio:.12g} "
            f"{spinodal.mean_length:.12g} "
            f"{spinodal.effective_susceptibility:.12g} "
            f"{spinodal.p2_gain:.12g} "
            f"{high_stiffness:.12g} "
            f"{relative_error:.12g} "
            f"{spectrum.leading_degree:d}"
        )

    print("lp Lmax rho_spinodal relative_to_infinite")
    for persistence_length in (3.0, 10.0, 100.0):
        infinite = solve_chapter5_wlc_infinite_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        for length_cutoff in (20, 40, 80, 160):
            finite = solve_chapter5_wlc_finite_spinodal(
                length_cutoff=length_cutoff,
                beta=1.0,
                stacking_energy=0.0,
                excluded_volume_scale=1.0,
                persistence_length=persistence_length,
            )
            relative = (
                finite.molecular_density - infinite.molecular_density
            ) / infinite.molecular_density
            print(
                f"{persistence_length:.12g} {length_cutoff:d} "
                f"{finite.molecular_density:.12g} {relative:.12g}"
            )

    scaled_remainders = []
    for persistence_length in (1000.0, 2000.0, 4000.0):
        exact = solve_chapter5_wlc_infinite_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        asymptotic = chapter5_wlc_high_stiffness_spinodal(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
        )
        scaled_remainders.append(
            (exact.molecular_density - asymptotic)
            * persistence_length**2
            / rigid.molecular_density
        )
    diagonal_error, off_diagonal_error, mass_derivative = _jacobian_check()
    long_chain_limit = chapter5_wlc_long_chain_spinodal_limit(
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    print(
        f"rigid_rho={rigid.molecular_density:.12g} "
        f"rigid_mean={rigid.mean_length:.12g}"
    )
    print(
        "scaled_high_stiffness_remainders="
        + ",".join(f"{value:.12g}" for value in scaled_remainders)
    )
    print(f"long_chain_lp10_rho_limit={long_chain_limit:.12g}")
    print(f"jacobian_diagonal_error={diagonal_error:.12g}")
    print(f"jacobian_off_diagonal_error={off_diagonal_error:.12g}")
    print(f"mass_field_derivative={mass_derivative:.12g}")

    failures = (
        diagonal_error > 5e-8
        or off_diagonal_error > 5e-8
        or mass_derivative > 5e-8
        or max(scaled_remainders) - min(scaled_remainders) > 5e-3
    )
    if failures:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

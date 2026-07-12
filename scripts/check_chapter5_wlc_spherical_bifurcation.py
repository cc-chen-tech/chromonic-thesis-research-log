#!/usr/bin/env python3
"""Reproduce the full-sphere WLC Onsager-Maier-Saupe spinodal."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_spherical_bifurcation import (
    chapter5_wlc_unified_high_stiffness_spinodal,
    chapter5_wlc_unified_rigid_spinodal,
    evaluate_chapter5_wlc_spherical_spectrum,
    solve_chapter5_wlc_unified_infinite_spinodal,
)
from chromonic.chapter6_spherocylinder import (
    evaluate_chapter6_spherocylinder_phase_residual,
    solve_chapter6_spherocylinder_phase,
)


def main() -> None:
    beta = 1.0
    stacking = 0.3
    excluded = 0.7
    reference_strength = 0.4
    spectrum = evaluate_chapter5_wlc_spherical_spectrum(
        molecular_density=2.0,
        length_cutoff=80,
        beta=beta,
        stacking_energy=stacking,
        excluded_volume_scale=excluded,
        maier_saupe_strength=reference_strength,
        persistence_length=10.0,
        angular_degrees=(2, 4, 6, 8),
    )
    print(
        "degree degeneracy kappa Xi gain_onsager gain_meanfield "
        "gain_total residual"
    )
    for index, degree in enumerate(spectrum.axisymmetric_state.angular_degrees):
        print(
            f"{degree:d} {spectrum.degree_degeneracies[index]:d} "
            f"{spectrum.axisymmetric_state.onsager_eigenvalues[index]:.12g} "
            f"{spectrum.axisymmetric_state.modal_susceptibility_densities[index]:.12g} "
            f"{spectrum.degree_onsager_gains[index]:.12g} "
            f"{spectrum.degree_meanfield_gains[index]:.12g} "
            f"{spectrum.degree_total_gains[index]:.12g} "
            f"{spectrum.degree_residual_eigenvalues[index]:.12g}"
        )

    failed = not (
        spectrum.leading_degree == 2
        and spectrum.leading_degeneracy == 5
        and np.array_equal(
            spectrum.degree_degeneracies,
            2 * spectrum.axisymmetric_state.angular_degrees + 1,
        )
    )
    for index, degree in enumerate(spectrum.axisymmetric_state.angular_degrees):
        selected = spectrum.mode_degrees == degree
        failed = failed or not (
            np.count_nonzero(selected) == 2 * degree + 1
            and np.allclose(
                spectrum.mode_total_gains[selected],
                spectrum.degree_total_gains[index],
                rtol=0.0,
                atol=0.0,
            )
        )

    basis = even_legendre_wlc_basis(8, 96)
    indices = np.arange(1, 7, dtype=float)
    diameter = 0.05
    jacobian_strength = 0.3
    solvent_mu = -0.5
    phase = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=indices,
        molecular_density=0.2,
        initial_field_coefficients=np.zeros(4),
        initial_monomer_chemical_potential_effective=-1.0,
        initial_log_aggregate_density=-2.0,
        initial_log_solvent_density=-1.0,
        solvent_reservoir_chemical_potential=solvent_mu,
        beta=1.0,
        stacking_energy=0.3,
        length_unit=1.0,
        rod_diameter=diameter,
        solvent_diameter=0.2,
        maier_saupe_strength=jacobian_strength,
        tolerance=1e-11,
        max_iterations=80,
    )
    phase_state = phase.result.state
    jacobian_step = 1e-6

    def p2_residual(amplitude: float) -> float:
        field = np.zeros(4)
        field[0] = amplitude
        return float(
            evaluate_chapter6_spherocylinder_phase_residual(
                basis=basis,
                length_indices=indices,
                molecular_density=phase_state.molecular_density,
                field_coefficients=field,
                monomer_chemical_potential_effective=(
                    phase.result.monomer_chemical_potential_effective
                ),
                log_aggregate_density=np.log(phase_state.aggregate_density),
                log_solvent_density=np.log(phase_state.solvent_density),
                solvent_reservoir_chemical_potential=solvent_mu,
                beta=1.0,
                stacking_energy=0.3,
                length_unit=1.0,
                rod_diameter=diameter,
                solvent_diameter=0.2,
                maier_saupe_strength=jacobian_strength,
            ).field_residuals[0]
        )

    numerical_jacobian = (
        p2_residual(jacobian_step) - p2_residual(-jacobian_step)
    ) / (2.0 * jacobian_step)
    rigid_susceptibility_density = float(
        np.dot(indices**2, phase_state.aggregate_densities)
    )
    predicted_jacobian = 1.0 - (
        np.pi * diameter / 16.0 + jacobian_strength / 5.0
    ) * rigid_susceptibility_density
    print("chapter6_jacobian predicted absolute_error")
    print(
        f"{numerical_jacobian:.12g} {predicted_jacobian:.12g} "
        f"{abs(numerical_jacobian - predicted_jacobian):.12g}"
    )
    failed = failed or not (
        phase.converged
        and abs(numerical_jacobian - predicted_jacobian) < 2e-7
    )

    strengths = (0.0, 0.1, 0.4, 1.0)
    persistences = (3.0, 10.0, 100.0, np.inf)
    print(
        "U lp rho_spinodal mean_length chi_bar gain_onsager "
        "gain_meanfield gain_total residual d_eff"
    )
    density_rows: dict[float, list[float]] = {
        persistence: [] for persistence in persistences
    }
    for strength in strengths:
        for persistence in persistences:
            if np.isinf(persistence):
                point = chapter5_wlc_unified_rigid_spinodal(
                    beta=beta,
                    stacking_energy=stacking,
                    excluded_volume_scale=excluded,
                    maier_saupe_strength=strength,
                )
            else:
                point = solve_chapter5_wlc_unified_infinite_spinodal(
                    beta=beta,
                    stacking_energy=stacking,
                    excluded_volume_scale=excluded,
                    maier_saupe_strength=strength,
                    persistence_length=persistence,
                )
            density_rows[persistence].append(point.molecular_density)
            print(
                f"{strength:.12g} {persistence:.12g} "
                f"{point.molecular_density:.12g} {point.mean_length:.12g} "
                f"{point.effective_susceptibility:.12g} "
                f"{point.onsager_gain:.12g} {point.meanfield_gain:.12g} "
                f"{point.total_gain:.12g} {point.spinodal_residual:.12g} "
                f"{point.effective_excluded_volume_scale:.12g}"
            )
            failed = failed or not (
                abs(point.spinodal_residual) < 2e-11
                and np.isclose(
                    point.onsager_gain + point.meanfield_gain,
                    point.total_gain,
                    rtol=0.0,
                    atol=2e-14,
                )
            )

    for densities in density_rows.values():
        failed = failed or not np.all(np.diff(densities) < 0.0)
    for strength_index in range(len(strengths)):
        finite = [
            density_rows[persistence][strength_index]
            for persistence in persistences[:-1]
        ]
        failed = failed or not (
            finite[0] > finite[1] > finite[2]
            > density_rows[np.inf][strength_index]
        )

    rigid = chapter5_wlc_unified_rigid_spinodal(
        beta=beta,
        stacking_energy=stacking,
        excluded_volume_scale=excluded,
        maier_saupe_strength=reference_strength,
    )
    print("lp exact_rho first_order_rho scaled_remainder")
    scaled_remainders = []
    for persistence in (1000.0, 2000.0, 4000.0):
        exact = solve_chapter5_wlc_unified_infinite_spinodal(
            beta=beta,
            stacking_energy=stacking,
            excluded_volume_scale=excluded,
            maier_saupe_strength=reference_strength,
            persistence_length=persistence,
        )
        asymptotic = chapter5_wlc_unified_high_stiffness_spinodal(
            beta=beta,
            stacking_energy=stacking,
            excluded_volume_scale=excluded,
            maier_saupe_strength=reference_strength,
            persistence_length=persistence,
        )
        scaled = (
            (exact.molecular_density - asymptotic)
            * persistence**2
            / rigid.molecular_density
        )
        scaled_remainders.append(scaled)
        print(
            f"{persistence:.12g} {exact.molecular_density:.12g} "
            f"{asymptotic:.12g} {scaled:.12g}"
        )
    failed = failed or not (
        np.all(np.isfinite(scaled_remainders))
        and max(scaled_remainders) - min(scaled_remainders) < 0.01
    )

    if failed:
        raise SystemExit("check=failed: spherical unified bifurcation mismatch")
    print("linear_eigenspace=Y_2m_fivefold")
    print("check=passed")


if __name__ == "__main__":
    main()

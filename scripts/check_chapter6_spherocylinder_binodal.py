#!/usr/bin/env python3
"""Reproduce the explicit-solvent Chapter 6 spherocylinder binodal."""

from __future__ import annotations

from chromonic.chapter6_spherocylinder import (
    scan_chapter6_spherocylinder_refinement,
)


def main() -> None:
    thermodynamic_failure = False
    print(
        "mu_s degree Lmax U rho_I rho_N rho_sI rho_sN mean_I mean_N "
        "S_N tau terminal_weight phase_residual monomer_mu_residual "
        "solvent_mu_residual pressure_residual root_status"
    )
    for strength in (0.0, 0.02):
        scan = scan_chapter6_spherocylinder_refinement(
            solvent_reservoir_chemical_potentials=(-6.0, -4.0, -2.0, 0.0),
            maximum_degrees=(12, 16, 20),
            length_cutoffs=(2, 3, 5, 10, 20, 40, 80, 160),
            quadrature_points=160,
            beta=1.0,
            stacking_energy=0.0,
            length_unit=1.0,
            rod_diameter=0.05,
            solvent_diameter=0.1,
            maier_saupe_strength=strength,
            initial_isotropic_molecular_density=40.0,
            initial_nematic_molecular_density=60.0,
            phase_tolerance=1e-8,
            coexistence_tolerance=2e-5,
            phase_max_iterations=60,
            coexistence_max_iterations=40,
            finite_difference_step=1e-6,
        )
        for point in scan.points:
            if point.length_cutoff < 20:
                continue
            result = point.root.result
            nematic = result.nematic.result.state
            print(
                f"{point.solvent_reservoir_chemical_potential:.12g} "
                f"{point.maximum_degree:d} "
                f"{point.length_cutoff:d} "
                f"{strength:.12g} "
                f"{result.isotropic_molecular_density:.12g} "
                f"{result.nematic_molecular_density:.12g} "
                f"{point.isotropic_solvent_density:.12g} "
                f"{point.nematic_solvent_density:.12g} "
                f"{point.isotropic_mean_length:.12g} "
                f"{point.nematic_mean_length:.12g} "
                f"{nematic.total_order_parameter:.12g} "
                f"{point.tail_exponent:.12g} "
                f"{point.terminal_molecular_weight:.12g} "
                f"{point.phase_residual:.12g} "
                f"{point.monomer_chemical_potential_residual:.12g} "
                f"{point.solvent_chemical_potential_residual:.12g} "
                f"{point.pressure_residual:.12g} "
                f"{point.root.status}"
            )
            thermodynamic_failure = (
                thermodynamic_failure
                or not point.root.result.isotropic.converged
                or not point.root.result.nematic.converged
                or not point.phase_residual < 1e-6
                or not point.monomer_chemical_potential_residual < 1e-6
                or not point.solvent_chemical_potential_residual < 1e-6
            )
        print(
            f"U={strength:g} "
            f"finite_roots_converged={str(scan.finite_roots_converged).lower()} "
            f"tails_normalizable={str(scan.tails_normalizable).lower()} "
            "length_cutoff_converged="
            f"{str(scan.length_cutoff_converged).lower()} "
            f"modal_cutoff_converged={str(scan.modal_cutoff_converged).lower()} "
            f"status={scan.status}"
        )
        if strength == 0.0 and not scan.finite_roots_converged:
            thermodynamic_failure = True
    if thermodynamic_failure:
        raise SystemExit("check=failed: finite thermodynamic root failure")
    print("check=passed")


if __name__ == "__main__":
    main()

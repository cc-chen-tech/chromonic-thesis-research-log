#!/usr/bin/env python3
"""Regenerate the WLC-solvent rigid-boundary-layer comparison."""

from __future__ import annotations

import numpy as np

from chromonic.chapter6_wlc_solvent import (
    scan_chapter6_wlc_solvent_refinement,
)
from chromonic.chapter6_wlc_solvent_asymptotics import (
    evaluate_chapter6_wlc_solvent_rigid_scaling,
    solve_chapter6_wlc_solvent_rigid_asymptote,
)


def _relative_change(left: float, right: float) -> float:
    return abs(right - left) / max(1.0, abs(right))


def main() -> None:
    asymptote = solve_chapter6_wlc_solvent_rigid_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        solvent_reservoir_chemical_potential=-4.0,
    )
    print(
        "limit rho_I rhoagg_I solvent_I mean_I pressure R A M Ctau CS CL "
        "expulsion stretch_B"
    )
    print(
        f"{asymptote.isotropic_molecular_density:.12g} "
        f"{asymptote.isotropic_aggregate_density:.12g} "
        f"{asymptote.isotropic_solvent_density:.12g} "
        f"{asymptote.isotropic_mean_length:.12g} "
        f"{asymptote.isotropic_osmotic_pressure:.12g} "
        f"{asymptote.nematic_density_amplitude:.12g} "
        f"{asymptote.localization_amplitude:.12g} "
        f"{asymptote.mean_length_amplitude:.12g} "
        f"{asymptote.tail_gap_amplitude:.12g} "
        f"{asymptote.order_defect_amplitude:.12g} "
        f"{asymptote.modal_scale_amplitude:.12g} "
        f"{asymptote.solvent_expulsion_amplitude:.12g} "
        f"{asymptote.chain_length_stretched_exponential_amplitude:.12g}"
    )

    scan = scan_chapter6_wlc_solvent_refinement(
        solvent_reservoir_chemical_potentials=(-4.0,),
        persistence_lengths=(5.0, 10.0, 30.0, 100.0),
        maximum_degrees=(16, 20),
        length_cutoffs=(20, 40, 80, 160),
        quadrature_points=160,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.0,
        initial_isotropic_molecular_density=20.0,
        initial_nematic_molecular_density=40.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=5e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        convergence_tolerance=0.05,
    )
    final_length = max(point.length_cutoff for point in scan.points)
    endpoints = [point for point in scan.points if point.length_cutoff == final_length]
    print(
        "lp degree rhoI rhoN meanN S tailgap solventN terminal "
        "rho_scaled mean_scaled gap_scaled order_scaled solvent_log_error "
        "pressure_residual status"
    )
    failed = False
    for point in endpoints:
        result = point.root.result
        nematic = result.nematic.result.state
        predicted = evaluate_chapter6_wlc_solvent_rigid_scaling(
            asymptote,
            point.persistence_length,
        )
        tail_gap = -point.nematic_tail_exponent
        defect = 1.0 - nematic.total_order_parameter
        print(
            f"{point.persistence_length:.12g} "
            f"{point.maximum_degree:d} "
            f"{result.isotropic_molecular_density:.12g} "
            f"{result.nematic_molecular_density:.12g} "
            f"{point.nematic_mean_length:.12g} "
            f"{nematic.total_order_parameter:.12g} "
            f"{tail_gap:.12g} "
            f"{point.nematic_solvent_density:.12g} "
            f"{point.terminal_molecular_weight:.12g} "
            f"{result.nematic_molecular_density / predicted.nematic_molecular_density:.12g} "
            f"{point.nematic_mean_length / predicted.nematic_mean_length:.12g} "
            f"{tail_gap / predicted.tail_gap:.12g} "
            f"{defect / predicted.order_parameter_defect:.12g} "
            f"{np.log(point.nematic_solvent_density) - predicted.nematic_solvent_log_density:.12g} "
            f"{point.pressure_residual:.12g} "
            f"{point.root.status}"
        )
        failed = failed or not (
            point.root.converged
            and point.isotropic_tail_exponent < 0.0
            and point.nematic_tail_exponent < 0.0
            and point.phase_residual < 1e-6
            and point.monomer_chemical_potential_residual < 1e-7
            and point.solvent_chemical_potential_residual < 1e-7
            and point.pressure_residual < 5e-5
        )

    print("cutoff lp degree left_L right_L drhoI drhoN dmeanN dtailgap")
    for persistence in (5.0, 10.0, 30.0, 100.0):
        for degree in (16, 20):
            points = [
                point
                for point in scan.points
                if point.persistence_length == persistence
                and point.maximum_degree == degree
            ]
            left, right = points[-2:]
            print(
                f"{persistence:.12g} {degree:d} "
                f"{left.length_cutoff:d} {right.length_cutoff:d} "
                f"{_relative_change(left.root.result.isotropic_molecular_density, right.root.result.isotropic_molecular_density):.12g} "
                f"{_relative_change(left.root.result.nematic_molecular_density, right.root.result.nematic_molecular_density):.12g} "
                f"{_relative_change(left.nematic_mean_length, right.nematic_mean_length):.12g} "
                f"{_relative_change(-left.nematic_tail_exponent, -right.nematic_tail_exponent):.12g}"
            )

    print("modal lp Lmax left_P right_P drhoI drhoN dmeanN dtailgap")
    for persistence in (5.0, 10.0, 30.0, 100.0):
        points = [
            point for point in endpoints if point.persistence_length == persistence
        ]
        left, right = points[-2:]
        print(
            f"{persistence:.12g} {final_length:d} "
            f"{left.maximum_degree:d} {right.maximum_degree:d} "
            f"{_relative_change(left.root.result.isotropic_molecular_density, right.root.result.isotropic_molecular_density):.12g} "
            f"{_relative_change(left.root.result.nematic_molecular_density, right.root.result.nematic_molecular_density):.12g} "
            f"{_relative_change(left.nematic_mean_length, right.nematic_mean_length):.12g} "
            f"{_relative_change(-left.nematic_tail_exponent, -right.nematic_tail_exponent):.12g}"
        )

    print(
        f"finite_roots_converged={str(scan.finite_roots_converged).lower()} "
        f"tails_normalizable={str(scan.tails_normalizable).lower()} "
        f"length_cutoff_converged={str(scan.length_cutoff_converged).lower()} "
        f"modal_cutoff_converged={str(scan.modal_cutoff_converged).lower()} "
        f"status={scan.status}"
    )
    if failed:
        raise SystemExit("check=failed: nonlinear WLC-solvent endpoint failure")
    print("check=passed")


if __name__ == "__main__":
    main()

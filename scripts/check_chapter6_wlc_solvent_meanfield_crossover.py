#!/usr/bin/env python3
"""Reproduce the WLC-solvent Maier-Saupe saddle-node crossover."""

from __future__ import annotations

from chromonic.chapter6_wlc_solvent import (
    scan_chapter6_wlc_solvent_refinement,
)
from chromonic.chapter6_wlc_solvent_asymptotics import (
    chapter6_wlc_solvent_fixed_meanfield_persistence_ceiling,
    evaluate_chapter6_wlc_solvent_meanfield_branch_scaling,
    evaluate_chapter6_wlc_solvent_meanfield_crossover,
    solve_chapter6_wlc_solvent_rigid_asymptote,
)


def main() -> None:
    asymptote = solve_chapter6_wlc_solvent_rigid_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        solvent_reservoir_chemical_potential=-4.0,
    )
    reference = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    critical = reference.critical_scaled_maier_saupe_strength
    fixed_strength = 0.02
    ceiling = chapter6_wlc_solvent_fixed_meanfield_persistence_ceiling(
        asymptote,
        maier_saupe_strength=fixed_strength,
    )
    print("critical_scaled_U fixed_U persistence_ceiling")
    print(f"{critical:.12g} {fixed_strength:.12g} {ceiling:.12g}")
    print(
        "fraction scaled_U turning maximum roots inverse_compressibility branch_status status"
    )
    for fraction in (0.0, 0.5, 0.9, 1.0, 1.1):
        crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
            asymptote,
            scaled_maier_saupe_strength=fraction * critical,
        )
        roots = ",".join(f"{root:.12g}" for root in crossover.density_amplitudes)
        inverse_compressibility = ",".join(
            f"{branch.scaled_inverse_compressibility:.12g}"
            for branch in crossover.branches
        )
        branch_status = ",".join(branch.status for branch in crossover.branches)
        print(
            f"{fraction:.12g} {crossover.scaled_maier_saupe_strength:.12g} "
            f"{crossover.turning_density_amplitude:.12g} "
            f"{crossover.maximum_pressure:.12g} {roots or '-'} "
            f"{inverse_compressibility or '-'} {branch_status or '-'} "
            f"{crossover.status}"
        )

    persistence_lengths = (5.0, 10.0, 30.0, 100.0)
    scan = scan_chapter6_wlc_solvent_refinement(
        solvent_reservoir_chemical_potentials=(-4.0,),
        persistence_lengths=persistence_lengths,
        maximum_degrees=(16,),
        length_cutoffs=(20, 40, 80),
        quadrature_points=128,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=fixed_strength,
        initial_isotropic_molecular_density=20.0,
        initial_nematic_molecular_density=40.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=5e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        convergence_tolerance=0.1,
    )
    print(
        "lp scaled_U scaled_ratio rhoI rhoN S tail actual_mu predicted_mu "
        "density_ratio stable pressure_residual converged status"
    )
    failed = False
    for persistence in persistence_lengths:
        point = next(
            point
            for point in scan.points
            if point.persistence_length == persistence and point.length_cutoff == 80
        )
        result = point.root.result
        scaled_strength = fixed_strength * persistence ** (2.0 / 5.0)
        crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
            asymptote,
            scaled_maier_saupe_strength=scaled_strength,
        )
        if crossover.branch_exists:
            branch_scaling = evaluate_chapter6_wlc_solvent_meanfield_branch_scaling(
                asymptote,
                crossover,
                branch_index=0,
                persistence_length=persistence,
            )
            predicted_mu = branch_scaling.physical_monomer_chemical_potential
            density_ratio = (
                result.nematic_molecular_density
                / branch_scaling.nematic_molecular_density
            )
            stable = branch_scaling.mechanically_stable
        else:
            predicted_mu = float("nan")
            density_ratio = float("nan")
            stable = False
        print(
            f"{persistence:.12g} {scaled_strength:.12g} "
            f"{scaled_strength / critical:.12g} "
            f"{result.isotropic_molecular_density:.12g} "
            f"{result.nematic_molecular_density:.12g} "
            f"{result.nematic.result.state.total_order_parameter:.12g} "
            f"{point.nematic_tail_exponent:.12g} "
            f"{result.nematic.result.monomer_chemical_potential:.12g} "
            f"{predicted_mu:.12g} {density_ratio:.12g} "
            f"{str(stable).lower()} "
            f"{abs(result.pressure_residual):.12g} "
            f"{str(point.root.converged).lower()} {point.root.status}"
        )
        if persistence < ceiling:
            failed = failed or not (
                point.root.converged
                and point.nematic_tail_exponent < 0.0
                and abs(result.pressure_residual) < 5e-5
            )
        else:
            failed = failed or not (
                not point.root.converged
                and point.root.status == "wlc_solvent_ordered_branch_lost"
                and abs(result.pressure_residual) > 0.1
            )
    if failed:
        raise SystemExit("check=failed: mean-field crossover mismatch")
    print("check=passed")


if __name__ == "__main__":
    main()

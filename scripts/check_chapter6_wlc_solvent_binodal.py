#!/usr/bin/env python3
"""Reproduce explicit-solvent finite-persistence WLC binodal diagnostics."""

from __future__ import annotations

from chromonic.chapter6_wlc_solvent import (
    scan_chapter6_wlc_solvent_refinement,
)


def _relative_change(left: float, right: float) -> float:
    return abs(right - left) / max(1.0, abs(right))


def _print_cutoff_deltas(label, scan) -> None:
    keys = sorted(
        {
            (
                point.solvent_reservoir_chemical_potential,
                point.persistence_length,
                point.maximum_degree,
            )
            for point in scan.points
        }
    )
    print(
        f"[{label}] cutoff convergence: mu_s lp degree left_L right_L drho_I drho_N dmean_N"
    )
    for solvent_mu, persistence, degree in keys:
        points = [
            point
            for point in scan.points
            if point.solvent_reservoir_chemical_potential == solvent_mu
            and point.persistence_length == persistence
            and point.maximum_degree == degree
        ]
        if len(points) < 2:
            continue
        left, right = points[-2:]
        print(
            f"{solvent_mu:.12g} {persistence:.12g} {degree:d} "
            f"{left.length_cutoff:d} {right.length_cutoff:d} "
            f"{_relative_change(left.root.result.isotropic_molecular_density, right.root.result.isotropic_molecular_density):.12g} "
            f"{_relative_change(left.root.result.nematic_molecular_density, right.root.result.nematic_molecular_density):.12g} "
            f"{_relative_change(left.nematic_mean_length, right.nematic_mean_length):.12g}"
        )


def _print_modal_deltas(label, scan) -> None:
    keys = sorted(
        {
            (
                point.solvent_reservoir_chemical_potential,
                point.persistence_length,
                point.length_cutoff,
            )
            for point in scan.points
        }
    )
    print(
        f"[{label}] modal convergence: mu_s lp Lmax left_P right_P drho_I drho_N dmean_N"
    )
    for solvent_mu, persistence, length_cutoff in keys:
        points = [
            point
            for point in scan.points
            if point.solvent_reservoir_chemical_potential == solvent_mu
            and point.persistence_length == persistence
            and point.length_cutoff == length_cutoff
        ]
        if len(points) < 2:
            continue
        left, right = points[-2:]
        print(
            f"{solvent_mu:.12g} {persistence:.12g} {length_cutoff:d} "
            f"{left.maximum_degree:d} {right.maximum_degree:d} "
            f"{_relative_change(left.root.result.isotropic_molecular_density, right.root.result.isotropic_molecular_density):.12g} "
            f"{_relative_change(left.root.result.nematic_molecular_density, right.root.result.nematic_molecular_density):.12g} "
            f"{_relative_change(left.nematic_mean_length, right.nematic_mean_length):.12g}"
        )


def _print_final(label, scan) -> bool:
    final_length = max(point.length_cutoff for point in scan.points)
    final_points = [
        point for point in scan.points if point.length_cutoff == final_length
    ]
    print(
        f"[{label}] mu_s lp degree Lmax rho_I rho_N solvent_I solvent_N "
        "mean_I mean_N S_N tail_I tail_N terminal phase mu solvent pressure status"
    )
    failure = False
    for point in final_points:
        result = point.root.result
        print(
            f"{point.solvent_reservoir_chemical_potential:.12g} "
            f"{point.persistence_length:.12g} "
            f"{point.maximum_degree:d} "
            f"{point.length_cutoff:d} "
            f"{result.isotropic_molecular_density:.12g} "
            f"{result.nematic_molecular_density:.12g} "
            f"{point.isotropic_solvent_density:.12g} "
            f"{point.nematic_solvent_density:.12g} "
            f"{point.isotropic_mean_length:.12g} "
            f"{point.nematic_mean_length:.12g} "
            f"{result.nematic.result.state.total_order_parameter:.12g} "
            f"{point.isotropic_tail_exponent:.12g} "
            f"{point.nematic_tail_exponent:.12g} "
            f"{point.terminal_molecular_weight:.12g} "
            f"{point.phase_residual:.12g} "
            f"{point.monomer_chemical_potential_residual:.12g} "
            f"{point.solvent_chemical_potential_residual:.12g} "
            f"{point.pressure_residual:.12g} "
            f"{point.root.status}"
        )
        failure = failure or not (
            point.root.converged
            and point.phase_residual < 1e-6
            and point.monomer_chemical_potential_residual < 1e-7
            and point.solvent_chemical_potential_residual < 1e-7
            and point.pressure_residual < 5e-5
        )
    print(
        f"[{label}] finite_roots_converged={str(scan.finite_roots_converged).lower()} "
        f"final_tails_normalizable={str(scan.tails_normalizable).lower()} "
        f"length_cutoff_converged={str(scan.length_cutoff_converged).lower()} "
        f"modal_cutoff_converged={str(scan.modal_cutoff_converged).lower()} "
        f"status={scan.status}"
    )
    _print_cutoff_deltas(label, scan)
    _print_modal_deltas(label, scan)
    return failure or not scan.finite_roots_converged


def main() -> None:
    common = dict(
        quadrature_points=128,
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
        convergence_tolerance=0.1,
    )
    solvent_scan = scan_chapter6_wlc_solvent_refinement(
        solvent_reservoir_chemical_potentials=(-6.0, -4.0, -2.0),
        persistence_lengths=(10.0,),
        maximum_degrees=(12, 16),
        length_cutoffs=(10, 20, 40),
        **common,
    )
    persistence_scan = scan_chapter6_wlc_solvent_refinement(
        solvent_reservoir_chemical_potentials=(-4.0,),
        persistence_lengths=(5.0, 10.0, 30.0),
        maximum_degrees=(12, 16),
        length_cutoffs=(10, 20, 40, 80),
        **common,
    )
    failure = _print_final("solvent", solvent_scan)
    failure = _print_final("persistence", persistence_scan) or failure
    if failure:
        raise SystemExit("check=failed: finite thermodynamic root failure")
    print("check=passed")


if __name__ == "__main__":
    main()

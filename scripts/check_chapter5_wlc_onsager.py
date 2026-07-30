#!/usr/bin/env python3
"""Reproduce the Chapter 5 axisymmetric WLC Onsager refinement scan."""

from __future__ import annotations

from chromonic.chapter5_wlc import scan_chapter5_wlc_refinement


def main() -> None:
    scan = scan_chapter5_wlc_refinement(
        persistence_lengths=(3.0, 5.0, 10.0, 30.0, 100.0),
        maximum_degrees=(12, 16, 20),
        length_cutoffs=(20, 40, 80, 160),
        quadrature_points=160,
        azimuth_points=160,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=3.2,
        initial_nematic_molecular_density=4.3,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
    )
    print(
        "lp degree Lmax rho_I rho_N mean_I mean_N S_N "
        "zeta_max tau_WLC terminal_weight phase_residual "
        "multiplier_residual pressure_residual root_status"
    )
    thermodynamic_failure = False
    for point in scan.points:
        coexistence = point.root.result
        state = coexistence.nematic.result.state
        print(
            f"{point.persistence_length:g} "
            f"{point.maximum_degree:d} "
            f"{point.length_cutoff:d} "
            f"{coexistence.isotropic_molecular_density:.12g} "
            f"{coexistence.nematic_molecular_density:.12g} "
            f"{point.isotropic_mean_length:.12g} "
            f"{point.nematic_mean_length:.12g} "
            f"{state.total_order_parameter:.12g} "
            f"{point.dominant_eigenvalue:.12g} "
            f"{point.tail_exponent:.12g} "
            f"{point.terminal_molecular_weight:.12g} "
            f"{point.phase_residual:.12g} "
            f"{point.multiplier_residual:.12g} "
            f"{point.pressure_residual:.12g} "
            f"{point.root.status}"
        )
        thermodynamic_failure = thermodynamic_failure or not point.root.converged
    print(f"finite_roots_converged={str(scan.finite_roots_converged).lower()}")
    print(f"tails_normalizable={str(scan.tails_normalizable).lower()}")
    print(
        "length_cutoff_converged="
        f"{str(scan.length_cutoff_converged).lower()}"
    )
    print(f"modal_cutoff_converged={str(scan.modal_cutoff_converged).lower()}")
    print(f"status={scan.status}")
    if thermodynamic_failure:
        raise SystemExit("check=failed: finite-cutoff thermodynamic root failure")
    print("check=passed")


if __name__ == "__main__":
    main()

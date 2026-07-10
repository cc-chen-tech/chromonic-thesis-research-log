#!/usr/bin/env python3
"""Reproduce the Chapter 5 semiflexible Gaussian persistence scan."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_semiflexible import (
    scan_chapter5_gaussian_semiflexible_persistence,
)


def main() -> None:
    scan = scan_chapter5_gaussian_semiflexible_persistence(
        persistence_lengths=(3.0, 5.0, 10.0, 30.0, 100.0, np.inf),
        length_cutoffs=(10, 20, 40, 80),
        grid_points=24,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=2.5,
        initial_nematic_molecular_density=3.5,
        phase_tolerance=1e-7,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=2e-5,
    )
    print(
        "lp Lmax rho_I rho_N mean_I mean_N alpha_min alpha_inf tau_G "
        "terminal_weight max_phase_residual multiplier_residual "
        "pressure_residual gaussian_status tail_status root_status"
    )
    thermodynamic_failure = False
    for point in scan.points:
        coexistence = point.root.result
        nematic = coexistence.nematic.result
        state = nematic.state
        tail = coexistence.tail
        print(
            f"{point.persistence_length:g} "
            f"{point.length_cutoff:d} "
            f"{coexistence.isotropic_molecular_density:.12g} "
            f"{coexistence.nematic_molecular_density:.12g} "
            f"{point.isotropic_mean_length:.12g} "
            f"{point.nematic_mean_length:.12g} "
            f"{state.minimum_significant_alignment:.12g} "
            f"{tail.alpha_infinity:.12g} "
            f"{tail.tail_exponent:.12g} "
            f"{point.terminal_molecular_weight:.12g} "
            f"{nematic.max_abs_residual:.12g} "
            f"{coexistence.multiplier_residual:.12g} "
            f"{coexistence.pressure_residual:.12g} "
            f"{state.gaussian_validity_status} "
            f"{tail.tail_status} "
            f"{point.root.status}"
        )
        thermodynamic_failure = thermodynamic_failure or not point.root.converged
    print(f"scan_converged={str(scan.converged).lower()}")
    print(f"status={scan.status}")
    if thermodynamic_failure:
        raise SystemExit("check=failed: finite-cutoff thermodynamic root failure")
    print("check=passed")


if __name__ == "__main__":
    main()

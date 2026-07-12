#!/usr/bin/env python3
"""Check the singular high-persistence WLC binodal scaling laws."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import scan_chapter5_wlc_refinement
from chromonic.chapter5_wlc_rigid_asymptotics import (
    evaluate_chapter5_wlc_rigid_binodal_scaling,
    solve_chapter5_wlc_rigid_binodal_asymptote,
)


def _effective_power(left: float, right: float, lp_left: float, lp_right: float) -> float:
    return float(np.log(right / left) / np.log(lp_right / lp_left))


def main() -> None:
    scan = scan_chapter5_wlc_refinement(
        persistence_lengths=(10.0, 30.0, 100.0),
        maximum_degrees=(28,),
        length_cutoffs=(20, 40, 80, 160),
        quadrature_points=192,
        azimuth_points=192,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
    )
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )
    print(
        "lp rho_I rho_N mean_N S_N delta rho_scaled mean_scaled "
        "delta_scaled defect_scaled asym_rho_N asym_mean_N asym_delta asym_S_N"
    )
    endpoints = {}
    for persistence_length in (10.0, 30.0, 100.0):
        point = next(
            candidate
            for candidate in scan.points
            if candidate.persistence_length == persistence_length
            and candidate.length_cutoff == 160
        )
        result = point.root.result
        state = result.nematic.result.state
        delta = -point.tail_exponent
        prediction = evaluate_chapter5_wlc_rigid_binodal_scaling(
            asymptote,
            persistence_length,
        )
        endpoints[persistence_length] = (
            result.nematic_molecular_density,
            state.mean_length,
            delta,
            1.0 - state.total_order_parameter,
        )
        print(
            f"{persistence_length:.12g} "
            f"{result.isotropic_molecular_density:.12g} "
            f"{result.nematic_molecular_density:.12g} "
            f"{state.mean_length:.12g} "
            f"{state.total_order_parameter:.12g} "
            f"{delta:.12g} "
            f"{result.nematic_molecular_density/persistence_length**0.2:.12g} "
            f"{state.mean_length/persistence_length**0.5:.12g} "
            f"{delta*persistence_length**0.5:.12g} "
            f"{(1.0-state.total_order_parameter)*persistence_length**0.8:.12g} "
            f"{prediction.nematic_molecular_density:.12g} "
            f"{prediction.nematic_mean_length:.12g} "
            f"{prediction.tail_gap:.12g} "
            f"{prediction.order_parameter:.12g}"
        )

    left = endpoints[30.0]
    right = endpoints[100.0]
    powers = {
        "rho_N": _effective_power(left[0], right[0], 30.0, 100.0),
        "mean_N": _effective_power(left[1], right[1], 30.0, 100.0),
        "delta": _effective_power(left[2], right[2], 30.0, 100.0),
        "order_defect": _effective_power(left[3], right[3], 30.0, 100.0),
    }
    print(
        f"rho_I_limit={asymptote.isotropic_molecular_density:.12g} "
        f"Pi_I_limit={asymptote.isotropic_osmotic_pressure:.12g} "
        f"rho_N_amplitude={asymptote.nematic_density_amplitude:.12g} "
        f"mean_amplitude={asymptote.mean_length_amplitude:.12g}"
    )
    for name, value in powers.items():
        print(f"effective_power_{name}={value:.12g}")
    print(f"finite_roots_converged={str(scan.finite_roots_converged).lower()}")
    print(f"tails_normalizable={str(scan.tails_normalizable).lower()}")
    print(f"length_cutoff_converged={str(scan.length_cutoff_converged).lower()}")
    failures = (
        not scan.finite_roots_converged
        or not scan.tails_normalizable
        or not scan.length_cutoff_converged
        or abs(powers["rho_N"] - 0.2) > 0.2
        or abs(powers["mean_N"] - 0.5) > 0.2
        or abs(powers["delta"] + 0.5) > 0.2
        or abs(powers["order_defect"] + 0.8) > 0.2
    )
    if failures:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

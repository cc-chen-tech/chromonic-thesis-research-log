#!/usr/bin/env python3
"""Regenerate finite-persistence roots and check rigid fractionation laws."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import scan_chapter5_wlc_refinement
from chromonic.chapter5_wlc_finite_fractionation import (
    evaluate_chapter5_wlc_coexistence_fractionation,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)
from chromonic.chapter5_wlc_rigid_fractionation import (
    evaluate_chapter5_wlc_rigid_fractionation_scaling,
)


def main() -> None:
    persistence_lengths = (10.0, 30.0, 100.0)
    scan = scan_chapter5_wlc_refinement(
        persistence_lengths=persistence_lengths,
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
    )
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    print(
        "lp mean_ratio crossover relative_tail tail_I tail_N "
        "asym_mean_ratio asym_crossover asym_relative crossover_mean_ratio "
        "terminal_slope_error"
    )
    actual_mean_ratios = []
    actual_crossovers = []
    actual_relative_tails = []
    predicted_crossover_ratios = []
    failure = not (
        scan.finite_roots_converged
        and scan.tails_normalizable
        and scan.length_cutoff_converged
    )
    for persistence_length in persistence_lengths:
        point = next(
            candidate
            for candidate in scan.points
            if candidate.persistence_length == persistence_length
            and candidate.length_cutoff == 160
        )
        law = evaluate_chapter5_wlc_coexistence_fractionation(point.root)
        prediction = evaluate_chapter5_wlc_rigid_fractionation_scaling(
            asymptote,
            persistence_length,
        )
        terminal_error = float(
            np.max(
                np.abs(
                    np.diff(law.log_density_ratios[-6:])
                    - law.relative_tail_exponent
                )
            )
        )
        crossover = float(law.first_enriched_length)
        crossover_mean_ratio = crossover / law.nematic_mean_length
        print(
            f"{persistence_length:.12g} "
            f"{law.mean_length_ratio:.12g} "
            f"{crossover:.12g} "
            f"{law.relative_tail_exponent:.12g} "
            f"{law.isotropic_tail_exponent:.12g} "
            f"{law.nematic_tail_exponent:.12g} "
            f"{prediction.mean_length_ratio:.12g} "
            f"{prediction.finite_gap_crossover_length:.12g} "
            f"{prediction.relative_tail_exponent:.12g} "
            f"{crossover_mean_ratio:.12g} "
            f"{terminal_error:.12g}"
        )
        actual_mean_ratios.append(law.mean_length_ratio)
        actual_crossovers.append(crossover)
        actual_relative_tails.append(law.relative_tail_exponent)
        predicted_crossover_ratios.append(
            prediction.crossover_to_nematic_mean_ratio
        )
        failure = failure or not (
            point.root.converged
            and law.tails_normalizable
            and law.relative_tail_exponent > 0.0
            and law.last_depleted_length < law.first_enriched_length
            and law.mean_length_ratio > 1.0
            and terminal_error < 2e-6
        )
    failure = failure or not (
        np.all(np.diff(actual_mean_ratios) > 0.0)
        and np.all(np.diff(actual_crossovers) >= 0.0)
        and np.all(np.diff(actual_relative_tails) > 0.0)
        and np.all(np.diff(predicted_crossover_ratios) < 0.0)
    )
    print(
        f"relative_tail_limit={-np.log(asymptote.isotropic_geometric_ratio):.12g} "
        "crossover_log_coefficient="
        f"{4.0/(-5.0*np.log(asymptote.isotropic_geometric_ratio)):.12g}"
    )
    if failure:
        raise SystemExit("check=failed")
    print("check=passed")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce the exact infinite-length annealed-WLC binodal closure."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import scan_chapter5_wlc_refinement
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
    solve_chapter5_wlc_infinite_coexistence,
)


STRENGTHS = (0.0, 0.1, 0.2, 0.4)
DEGREES = (8, 12, 16)
LENGTH_CUTOFFS = (10, 20, 40)


def _relative_change(left: float, right: float) -> float:
    return abs(right - left) / max(1.0, abs(left), abs(right))


def main() -> None:
    all_finite = True
    all_infinite = True
    all_tails = True
    length_removed = True
    modal_converged = True
    physical_crossings = True
    print(
        "kind U degree Lmax rho_I rho_N S_N mean_I mean_N tail_I tail_N "
        "omitted_mass_fraction pressure_residual multiplier_residual"
    )
    for strength in STRENGTHS:
        scan = scan_chapter5_wlc_refinement(
            persistence_lengths=(10.0,),
            maximum_degrees=DEGREES,
            length_cutoffs=LENGTH_CUTOFFS,
            quadrature_points=128,
            azimuth_points=128,
            beta=1.0,
            stacking_energy=0.3,
            excluded_volume_scale=0.7,
            initial_isotropic_molecular_density=2.5,
            initial_nematic_molecular_density=3.2,
            phase_tolerance=1e-8,
            coexistence_tolerance=2e-5,
            phase_max_iterations=80,
            coexistence_max_iterations=60,
            maier_saupe_strength=strength,
        )
        all_finite = all_finite and scan.finite_roots_converged
        all_tails = all_tails and scan.tails_normalizable
        infinite_by_degree = {}
        for degree in DEGREES:
            finite = next(
                point
                for point in scan.points
                if point.maximum_degree == degree and point.length_cutoff == 40
            )
            finite_nematic = finite.root.result.nematic.result
            infinite = solve_chapter5_wlc_infinite_coexistence(
                basis=finite_nematic.state.basis,
                initial_isotropic_molecular_density=(
                    finite.root.result.isotropic_molecular_density
                ),
                initial_nematic_molecular_density=(
                    finite.root.result.nematic_molecular_density
                ),
                initial_field_coefficients=(
                    finite_nematic.state.field_coefficients
                ),
                initial_lambda_effective=finite_nematic.lambda_effective,
                beta=1.0,
                stacking_energy=0.3,
                excluded_volume_scale=0.7,
                persistence_length=10.0,
                phase_tolerance=1e-10,
                coexistence_tolerance=2e-8,
                phase_max_iterations=80,
                coexistence_max_iterations=80,
                maier_saupe_strength=strength,
            )
            infinite_by_degree[degree] = infinite
            all_infinite = all_infinite and infinite.converged
            all_tails = all_tails and infinite.result.tails_normalizable
            physical_crossings = physical_crossings and (
                infinite.transition_direction == "isotropic_to_nematic"
            )

        finest_infinite = infinite_by_degree[16].result
        finite_points = []
        omitted_fractions = []
        for cutoff in LENGTH_CUTOFFS:
            point = next(
                point
                for point in scan.points
                if point.maximum_degree == 16 and point.length_cutoff == cutoff
            )
            result = point.root.result
            nematic = result.nematic.result
            omitted = evaluate_chapter5_wlc_spectral_population(
                propagator=nematic.state.propagator,
                lambda_effective=nematic.lambda_effective,
                beta=1.0,
                stacking_energy=0.3,
                minimum_length=cutoff + 1,
            )
            omitted_fraction = (
                omitted.molecular_density / result.nematic_molecular_density
            )
            finite_points.append(point)
            omitted_fractions.append(omitted_fraction)
            print(
                f"finite {strength:.1f} 16 {cutoff:d} "
                f"{result.isotropic_molecular_density:.12g} "
                f"{result.nematic_molecular_density:.12g} "
                f"{nematic.state.total_order_parameter:.12g} "
                f"{point.isotropic_mean_length:.12g} "
                f"{point.nematic_mean_length:.12g} "
                f"{point.isotropic_tail_exponent:.12g} "
                f"{point.tail_exponent:.12g} "
                f"{omitted_fraction:.12g} "
                f"{point.pressure_residual:.12g} "
                f"{point.multiplier_residual:.12g}"
            )

        for degree in DEGREES:
            result = infinite_by_degree[degree].result
            nematic = result.nematic.result.state
            print(
                f"infinite {strength:.1f} {degree:d} inf "
                f"{result.isotropic_molecular_density:.12g} "
                f"{result.nematic_molecular_density:.12g} "
                f"{nematic.total_order_parameter:.12g} "
                f"{result.isotropic.mean_length:.12g} "
                f"{nematic.mean_length:.12g} "
                f"{result.isotropic.tail_exponent:.12g} "
                f"{nematic.spectral_population.tail_exponent:.12g} "
                "0 "
                f"{abs(result.pressure_residual):.12g} "
                f"{abs(result.multiplier_residual):.12g}"
            )

        cutoff_errors = []
        for point in finite_points:
            changes = (
                _relative_change(
                    point.root.result.isotropic_molecular_density,
                    finest_infinite.isotropic_molecular_density,
                ),
                _relative_change(
                    point.root.result.nematic_molecular_density,
                    finest_infinite.nematic_molecular_density,
                ),
                _relative_change(
                    point.isotropic_mean_length,
                    finest_infinite.isotropic.mean_length,
                ),
                _relative_change(
                    point.nematic_mean_length,
                    finest_infinite.nematic.result.state.mean_length,
                ),
            )
            cutoff_errors.append(max(changes))
        length_removed = length_removed and bool(
            np.all(np.diff(cutoff_errors) < 0.0)
            and np.all(np.diff(omitted_fractions) < 0.0)
            and omitted_fractions[-1] < 1e-3
            and cutoff_errors[-1] < 1e-3
            and cutoff_errors[-1] >= 0.25 * omitted_fractions[-1]
            and cutoff_errors[-1] <= 3.0 * omitted_fractions[-1]
        )
        left = infinite_by_degree[12].result
        right = infinite_by_degree[16].result
        modal_changes = (
            _relative_change(
                left.isotropic_molecular_density,
                right.isotropic_molecular_density,
            ),
            _relative_change(
                left.nematic_molecular_density,
                right.nematic_molecular_density,
            ),
            _relative_change(
                left.isotropic.mean_length,
                right.isotropic.mean_length,
            ),
            _relative_change(
                left.nematic.result.state.mean_length,
                right.nematic.result.state.mean_length,
            ),
        )
        modal_converged = modal_converged and max(modal_changes) < 1e-3
        print(
            f"U={strength:.1f} max_L40_to_infinite_change="
            f"{cutoff_errors[-1]:.12g} max_P12_to_P16_change="
            f"{max(modal_changes):.12g} cutoff_errors="
            + ",".join(f"{value:.12g}" for value in cutoff_errors)
        )

    print(f"finite_roots={str(all_finite).lower()}")
    print(f"infinite_roots={str(all_infinite).lower()}")
    print(f"two_phase_tails={str(all_tails).lower()}")
    print(f"physical_I_to_N_crossings={str(physical_crossings).lower()}")
    print(f"length_cutoff_removed={str(length_removed).lower()}")
    print(f"modal_cutoff_converged={str(modal_converged).lower()}")
    if not all(
        (
            all_finite,
            all_infinite,
            all_tails,
            physical_crossings,
            length_removed,
            modal_converged,
        )
    ):
        raise SystemExit("check=failed")
    print("check=passed: exact finite-modal infinite-length binodal")


if __name__ == "__main__":
    main()

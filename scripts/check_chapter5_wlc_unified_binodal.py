#!/usr/bin/env python3
"""Reproduce the unified annealed-WLC Onsager-Maier-Saupe binodal."""

from __future__ import annotations

from chromonic.chapter5_wlc import scan_chapter5_wlc_refinement
from chromonic.chapter5_wlc_finite_fractionation import (
    evaluate_chapter5_wlc_coexistence_fractionation,
)


MAIER_SAUPE_STRENGTHS = (0.0, 0.1, 0.2, 0.4)


def main() -> None:
    scans = []
    final_rows = []
    print(
        "U degree Lmax rho_I rho_N S_N mean_I mean_N tail_I tail_N "
        "terminal_weight phase_residual multiplier_residual pressure_residual"
    )
    for strength in MAIER_SAUPE_STRENGTHS:
        scan = scan_chapter5_wlc_refinement(
            persistence_lengths=(10.0,),
            maximum_degrees=(8, 12, 16),
            length_cutoffs=(10, 20, 40),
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
            finite_difference_step=1e-5,
            maier_saupe_strength=strength,
        )
        scans.append(scan)
        for point in scan.points:
            if point.maximum_degree != 16:
                continue
            result = point.root.result
            state = result.nematic.result.state
            print(
                f"{strength:.1f} {point.maximum_degree:d} "
                f"{point.length_cutoff:d} "
                f"{result.isotropic_molecular_density:.12g} "
                f"{result.nematic_molecular_density:.12g} "
                f"{state.total_order_parameter:.12g} "
                f"{point.isotropic_mean_length:.12g} "
                f"{point.nematic_mean_length:.12g} "
                f"{point.isotropic_tail_exponent:.12g} "
                f"{point.tail_exponent:.12g} "
                f"{point.terminal_molecular_weight:.12g} "
                f"{point.phase_residual:.12g} "
                f"{point.multiplier_residual:.12g} "
                f"{point.pressure_residual:.12g}"
            )

        final = next(
            point
            for point in scan.points
            if point.maximum_degree == 16 and point.length_cutoff == 40
        )
        law = evaluate_chapter5_wlc_coexistence_fractionation(final.root)
        final_rows.append((strength, final, law))
        print(
            f"U={strength:.1f} status={scan.status} "
            f"finite_roots={str(scan.finite_roots_converged).lower()} "
            f"tails={str(scan.tails_normalizable).lower()} "
            f"length_cutoff={str(scan.length_cutoff_converged).lower()} "
            f"modal_cutoff={str(scan.modal_cutoff_converged).lower()} "
            f"mean_ratio={law.mean_length_ratio:.12g} "
            f"last_depleted={law.last_depleted_length} "
            f"first_enriched={law.first_enriched_length} "
            f"relative_tail={law.relative_tail_exponent:.12g} "
            f"ratio_error={law.max_abs_reconstruction_error:.12g}"
        )

    finite_gate = all(scan.finite_roots_converged for scan in scans)
    tail_gate = all(scan.tails_normalizable for scan in scans)
    modal_gate = all(scan.modal_cutoff_converged for scan in scans)
    bounded_length_verdict = all(
        scan.status == "wlc_length_cutoff_not_converged" for scan in scans
    )
    fractionation_gate = all(
        law.mean_length_ratio > 1.0
        and law.tails_normalizable
        and law.relative_tail_exponent > 0.0
        and law.max_abs_reconstruction_error < 1e-10
        and law.last_depleted_length is not None
        and law.first_enriched_length is not None
        for _, _, law in final_rows
    )
    isotropic_density_decreases = all(
        left[1].root.result.isotropic_molecular_density
        > right[1].root.result.isotropic_molecular_density
        for left, right in zip(final_rows, final_rows[1:])
    )
    order_increases = all(
        left[1].root.result.nematic.result.state.total_order_parameter
        < right[1].root.result.nematic.result.state.total_order_parameter
        for left, right in zip(final_rows, final_rows[1:])
    )
    print(f"finite_gate={str(finite_gate).lower()}")
    print(f"tail_gate={str(tail_gate).lower()}")
    print(f"modal_gate={str(modal_gate).lower()}")
    print(
        "bounded_length_verdict=wlc_length_cutoff_not_converged"
        if bounded_length_verdict
        else "bounded_length_verdict=unexpected"
    )
    print(f"fractionation_gate={str(fractionation_gate).lower()}")
    print(
        "isotropic_density_decreases_with_U="
        f"{str(isotropic_density_decreases).lower()}"
    )
    print(f"nematic_order_increases_with_U={str(order_increases).lower()}")
    if not all(
        (
            finite_gate,
            tail_gate,
            modal_gate,
            bounded_length_verdict,
            fractionation_gate,
            isotropic_density_decreases,
            order_increases,
        )
    ):
        raise SystemExit("check=failed")
    print("check=passed: finite roots only; infinite-length convergence not claimed")


if __name__ == "__main__":
    main()

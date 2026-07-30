#!/usr/bin/env python3
"""Reproduce the tensor cubic selection at the unified WLC spinodal."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc_spherical_subcritical import (
    chapter5_wlc_l2_tensor_invariants,
    chapter5_wlc_tensor_cubic_potential,
    chapter5_wlc_uniaxial_field_tensor,
    evaluate_chapter5_wlc_spherical_subcritical_spinodal,
)


def _fixed_norm_tensors(amplitude: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prolate = chapter5_wlc_uniaxial_field_tensor(
        -amplitude,
        np.array([0.0, 0.0, 1.0]),
    )
    oblate = chapter5_wlc_uniaxial_field_tensor(
        amplitude,
        np.array([0.0, 0.0, 1.0]),
    )
    trace_square = float(np.trace(prolate @ prolate))
    eigenvalue = float(np.sqrt(trace_square / 2.0))
    biaxial = np.diag([eigenvalue, 0.0, -eigenvalue])
    return prolate, biaxial, oblate


def main() -> None:
    beta = 1.0
    stacking = 0.3
    excluded = 0.7
    amplitude = 0.2
    prolate, biaxial, oblate = _fixed_norm_tensors(amplitude)
    invariant_rows = [
        chapter5_wlc_l2_tensor_invariants(tensor)
        for tensor in (prolate, biaxial, oblate)
    ]
    print("symmetry TrA2 TrA3 biaxiality cubic_margin")
    for name, invariants in zip(
        ("prolate", "biaxial", "oblate"),
        invariant_rows,
    ):
        print(
            f"{name} {invariants.trace_square:.12g} "
            f"{invariants.trace_cube:.12g} {invariants.biaxiality:.12g} "
            f"{invariants.cubic_inequality_margin:.12g}"
        )

    trace_squares = [row.trace_square for row in invariant_rows]
    failed = not np.allclose(trace_squares, trace_squares[0], rtol=2e-14)
    failed = failed or not (
        invariant_rows[0].biaxiality < 1e-12
        and invariant_rows[1].biaxiality > 1.0 - 1e-12
        and invariant_rows[2].biaxiality < 1e-12
    )

    print(
        "U lp rho_spinodal mean_length gain_onsager gain_meanfield "
        "cubic_density B Phi_prolate Phi_biaxial Phi_oblate selection"
    )
    for strength in (0.0, 0.1, 0.4, 1.0):
        for persistence in (3.0, 10.0, 100.0):
            state = evaluate_chapter5_wlc_spherical_subcritical_spinodal(
                beta=beta,
                stacking_energy=stacking,
                excluded_volume_scale=excluded,
                maier_saupe_strength=strength,
                persistence_length=persistence,
            )
            potentials = [
                chapter5_wlc_tensor_cubic_potential(state, tensor)
                for tensor in (prolate, biaxial, oblate)
            ]
            print(
                f"{strength:.12g} {persistence:.12g} "
                f"{state.unified_spinodal.molecular_density:.12g} "
                f"{state.unified_spinodal.mean_length:.12g} "
                f"{state.onsager_gain_fraction:.12g} "
                f"{state.meanfield_gain_fraction:.12g} "
                f"{state.cubic_partition_density:.12g} "
                f"{state.cubic_residual_coefficient:.12g} "
                f"{potentials[0]:.12g} {potentials[1]:.12g} "
                f"{potentials[2]:.12g} {state.selected_symmetry}"
            )
            failed = failed or not (
                state.cubic_residual_coefficient > 0.0
                and np.isclose(
                    state.cubic_residual_coefficient,
                    state.source_subcritical.cubic_residual_coefficient,
                    rtol=2e-14,
                )
                and potentials[0] < potentials[1] < potentials[2]
                and state.selected_symmetry == "prolate_uniaxial"
            )

    pure_meanfield = evaluate_chapter5_wlc_spherical_subcritical_spinodal(
        beta=beta,
        stacking_energy=stacking,
        excluded_volume_scale=0.0,
        maier_saupe_strength=0.4,
        persistence_length=10.0,
    )
    failed = failed or not (
        pure_meanfield.onsager_gain_fraction == 0.0
        and pure_meanfield.meanfield_gain_fraction == 1.0
        and pure_meanfield.cubic_residual_coefficient > 0.0
    )
    print(
        "pure_MS_B gain_onsager gain_meanfield selection"
    )
    print(
        f"{pure_meanfield.cubic_residual_coefficient:.12g} "
        f"{pure_meanfield.onsager_gain_fraction:.12g} "
        f"{pure_meanfield.meanfield_gain_fraction:.12g} "
        f"{pure_meanfield.selected_symmetry}"
    )
    if failed:
        raise SystemExit("check=failed: spherical cubic selection mismatch")
    print("ordinary_spinodal_selection=prolate_uniaxial")
    print("check=passed")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce the finite-packing WLC rigid boundary layer."""

from __future__ import annotations

import numpy as np

from chromonic.chapter6_wlc_parsons_lee_asymptotics import (
    evaluate_chapter6_wlc_parsons_lee_dense_scaling,
    solve_chapter6_wlc_parsons_lee_rigid_asymptote,
)


def _solve(strength: float):
    return solve_chapter6_wlc_parsons_lee_rigid_asymptote(
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        solvent_reservoir_chemical_potential=-4.0,
        maier_saupe_strength=strength,
    )


def main() -> None:
    print(
        "U rho_I rho_a,I rho_s,I eta_I mean_l_I Pi_I mu "
        "rho_cp Pi_hard_star E residual status"
    )
    asymptotes = []
    failed = False
    for strength in (0.0, 0.001, 0.005, 0.02):
        asymptote = _solve(strength)
        asymptotes.append(asymptote)
        pressure_reconstruction = (
            asymptote.dense_pressure_coefficient
            * asymptote.free_volume_amplitude ** (-7.0 / 3.0)
        )
        print(
            f"{strength:.12g} "
            f"{asymptote.isotropic_molecular_density:.12g} "
            f"{asymptote.isotropic_aggregate_density:.12g} "
            f"{asymptote.isotropic_solvent_density:.12g} "
            f"{asymptote.isotropic_packing_fraction:.12g} "
            f"{asymptote.isotropic_mean_length:.12g} "
            f"{asymptote.isotropic_osmotic_pressure:.12g} "
            f"{asymptote.isotropic_monomer_chemical_potential:.12g} "
            f"{asymptote.close_packing_molecular_density:.12g} "
            f"{asymptote.required_dense_hard_core_pressure:.12g} "
            f"{asymptote.free_volume_amplitude:.12g} "
            f"{asymptote.max_abs_isotropic_residual:.12g} "
            f"{asymptote.status}"
        )
        failed = failed or not (
            asymptote.max_abs_isotropic_residual < 1e-10
            and np.isclose(
                asymptote.isotropic_monomer_chemical_potential,
                asymptote.dense_monomer_chemical_potential,
                rtol=0.0,
                atol=2e-10,
            )
            and np.isclose(
                pressure_reconstruction,
                asymptote.required_dense_hard_core_pressure,
                rtol=2e-13,
                atol=0.0,
            )
        )

    if not all(
        left.isotropic_molecular_density > right.isotropic_molecular_density
        for left, right in zip(asymptotes, asymptotes[1:])
    ):
        failed = True

    reference = asymptotes[-1]
    print(
        "lp epsilon eta rho_N alpha one_minus_S modal_scale "
        "log_mean_leading log_rho_s_N status"
    )
    dense_points = []
    for persistence in (1e7, 1e10, 1e14):
        point = evaluate_chapter6_wlc_parsons_lee_dense_scaling(
            reference,
            persistence_length=persistence,
        )
        dense_points.append(point)
        print(
            f"{persistence:.12g} {point.free_volume_fraction:.12g} "
            f"{point.packing_fraction:.12g} {point.molecular_density:.12g} "
            f"{point.localization_parameter:.12g} "
            f"{point.order_parameter_defect:.12g} {point.modal_scale:.12g} "
            f"{point.leading_log_mean_length:.12g} "
            f"{point.nematic_solvent_log_density:.12g} {point.status}"
        )

    failed = failed or not all(
        left.free_volume_fraction > right.free_volume_fraction
        and left.localization_parameter < right.localization_parameter
        and left.order_parameter_defect > right.order_parameter_defect
        and left.modal_scale < right.modal_scale
        and left.leading_log_mean_length < right.leading_log_mean_length
        and left.nematic_solvent_log_density
        > right.nematic_solvent_log_density
        for left, right in zip(dense_points, dense_points[1:])
    )
    low, high = dense_points[0], dense_points[-1]
    persistence_ratio = high.persistence_length / low.persistence_length
    solvent_depletion_ratio = (
        reference.solvent_reservoir_chemical_potential
        - high.nematic_solvent_log_density
    ) / (
        reference.solvent_reservoir_chemical_potential
        - low.nematic_solvent_log_density
    )
    failed = failed or not all(
        (
            np.isclose(
                high.free_volume_fraction / low.free_volume_fraction,
                persistence_ratio ** (-1.0 / 7.0),
            ),
            np.isclose(
                high.localization_parameter / low.localization_parameter,
                persistence_ratio ** (6.0 / 7.0),
            ),
            np.isclose(
                high.order_parameter_defect / low.order_parameter_defect,
                persistence_ratio ** (-6.0 / 7.0),
            ),
            np.isclose(
                high.modal_scale / low.modal_scale,
                persistence_ratio ** (3.0 / 7.0),
            ),
            np.isclose(
                high.leading_log_mean_length / low.leading_log_mean_length,
                persistence_ratio ** (2.0 / 7.0),
            ),
            np.isclose(
                solvent_depletion_ratio,
                persistence_ratio ** (2.0 / 7.0),
            ),
        )
    )
    if failed:
        raise SystemExit("check=failed: Parsons-Lee rigid asymptote mismatch")
    print("interpretation=formal_gas_dense_collapse_not_phase_identification")
    print("check=passed")


if __name__ == "__main__":
    main()

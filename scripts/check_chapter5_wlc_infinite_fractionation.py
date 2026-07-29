#!/usr/bin/env python3
"""Reproduce exact-infinite Chapter 5 WLC fractionation laws."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite_fractionation import (
    evaluate_chapter5_wlc_infinite_fractionation,
    evaluate_chapter5_wlc_infinite_fractionation_modal_error,
    evaluate_chapter5_wlc_infinite_rigid_fractionation_powers,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    continue_chapter5_wlc_infinite_rigid_refinement,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)
from chromonic.chapter5_wlc_rigid_fractionation import (
    evaluate_chapter5_wlc_rigid_fractionation_scaling,
)
from chromonic.chapter5_wlc_parent_branch import (
    evaluate_chapter5_wlc_infinite_parent_branch,
)


SCHEDULE = (
    (10.0, (18, 20)),
    (20.0, (22, 24)),
    (30.0, (26, 28)),
    (50.0, (36, 40)),
    (70.0, (40, 42)),
    (100.0, (42, 44)),
    (150.0, (52, 56)),
    (200.0, (56, 58)),
    (300.0, (60, 62)),
)
LENGTHS = np.arange(1, 201, dtype=int)
PARENT_MOLECULAR_DENSITY = 2.0


def main() -> None:
    basis = even_legendre_wlc_basis(18, 192)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004]
            + [0.0] * (len(basis.degrees) - 5)
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=80,
        coexistence_max_iterations=60,
        azimuth_points=192,
    )
    if not finite.converged:
        raise SystemExit("check=failed: finite initialization seed")
    nematic = finite.result.nematic.result
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=SCHEDULE,
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=nematic.state.field_coefficients,
        initial_lambda_effective=nematic.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        quadrature_points=192,
        modal_tolerance=5e-4,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=120,
        coexistence_max_iterations=120,
    )
    parent_branch = evaluate_chapter5_wlc_infinite_parent_branch(
        refinement,
        parent_molecular_density=PARENT_MOLECULAR_DENSITY,
        residual_tolerance=2e-5,
    )
    print(
        "parent_lp parent_degree parent_rho0 parent_rho_I parent_rho_N "
        "phi_I phi_N reconstructed_parent parent_S_N parent_mean_I "
        "parent_mean_N parent_tail_I parent_tail_N parent_phase_residual "
        "parent_multiplier_residual parent_pressure_residual "
        "parent_lever_residual parent_unified_residual parent_modal_error "
        "parent_crossing parent_status"
    )
    for point in parent_branch.points:
        print(
            f"{point.persistence_length:.12g} "
            f"{point.maximum_degree:d} "
            f"{point.parent_molecular_density:.12g} "
            f"{point.isotropic_molecular_density:.12g} "
            f"{point.nematic_molecular_density:.12g} "
            f"{point.isotropic_fraction:.12g} "
            f"{point.nematic_fraction:.12g} "
            f"{point.reconstructed_parent_molecular_density:.12g} "
            f"{point.nematic_order_parameter:.12g} "
            f"{point.isotropic_mean_length:.12g} "
            f"{point.nematic_mean_length:.12g} "
            f"{point.isotropic_tail_gap:.12g} "
            f"{point.nematic_tail_gap:.12g} "
            f"{point.phase_residual:.12g} "
            f"{point.multiplier_residual:.12g} "
            f"{point.pressure_residual:.12g} "
            f"{point.lever_residual:.12g} "
            f"{point.unified_residual:.12g} "
            f"{point.modal_error:.12g} "
            f"{point.transition_direction} {point.status}"
        )
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    modal_errors = {
        persistence: refinement.modal_errors[index]
        for index, (persistence, _) in enumerate(SCHEDULE)
    }
    print(
        "lp degree rho_I rho_N mean_I mean_N mean_ratio tail_I tail_N "
        "relative_tail sampled_crossover spectral_crossover predicted_crossover "
        "sampled_over_mean spectral_over_mean modal_error fractionation_modal_error "
        "crossing reconstruction"
    )
    laws = []
    for persistence, degrees in SCHEDULE:
        point = next(
            candidate
            for candidate in refinement.points
            if candidate.persistence_length == persistence
            and candidate.maximum_degree == degrees[-1]
        )
        law = evaluate_chapter5_wlc_infinite_fractionation(point.root, LENGTHS)
        prediction = evaluate_chapter5_wlc_rigid_fractionation_scaling(
            asymptote,
            persistence,
        )
        fractionation_modal_error = (
            evaluate_chapter5_wlc_infinite_fractionation_modal_error(
                refinement,
                persistence,
                LENGTHS,
            )
        )
        laws.append(law)
        reconstruction = max(
            law.max_abs_partition_reconstruction_error,
            law.max_abs_thermodynamic_reconstruction_error,
        )
        print(
            f"{persistence:.12g} {point.maximum_degree:d} "
            f"{point.isotropic_molecular_density:.12g} "
            f"{point.nematic_molecular_density:.12g} "
            f"{law.isotropic_mean_length:.12g} "
            f"{law.nematic_mean_length:.12g} "
            f"{law.mean_length_ratio:.12g} "
            f"{law.isotropic_tail_exponent:.12g} "
            f"{law.nematic_tail_exponent:.12g} "
            f"{law.relative_tail_exponent:.12g} "
            f"{law.first_enriched_length:d} "
            f"{law.spectral_crossover_length:.12g} "
            f"{prediction.finite_gap_crossover_length:.12g} "
            f"{law.first_enriched_length/law.nematic_mean_length:.12g} "
            f"{law.spectral_crossover_length/law.nematic_mean_length:.12g} "
            f"{modal_errors[persistence]:.12g} "
            f"{fractionation_modal_error:.12g} "
            f"{point.root.transition_direction} {reconstruction:.12g}"
        )

    low = evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
        refinement,
        left_persistence_length=30.0,
        right_persistence_length=100.0,
        lengths=LENGTHS,
    )
    high = evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
        refinement,
        left_persistence_length=100.0,
        right_persistence_length=300.0,
        lengths=LENGTHS,
    )
    for label, powers in (("30_to_100", low), ("100_to_300", high)):
        print(
            f"window={label} "
            f"mean_ratio_power={powers.mean_length_ratio_power:.12g} "
            f"power_error={powers.mean_length_ratio_power_error:.12g} "
            f"left_tail_error={powers.left_relative_tail_error:.12g} "
            f"right_tail_error={powers.right_relative_tail_error:.12g} "
            f"status={powers.status}"
        )

    sampled = np.array([law.first_enriched_length for law in laws], dtype=float)
    sampled_to_mean = np.array(
        [law.first_enriched_length / law.nematic_mean_length for law in laws]
    )
    spectral_to_mean = np.array(
        [law.spectral_crossover_length / law.nematic_mean_length for law in laws]
    )
    reconstruction_closed = all(
        law.max_abs_partition_reconstruction_error < 2e-10
        and law.max_abs_thermodynamic_reconstruction_error < 2e-10
        for law in laws
    )
    relative_enrichment = all(
        law.tails_normalizable
        and law.relative_tail_exponent > 0.0
        and law.single_sampled_crossover
        for law in laws
    )
    fractionation_modal_converged = all(
        evaluate_chapter5_wlc_infinite_fractionation_modal_error(
            refinement,
            persistence,
            LENGTHS,
        )
        < refinement.modal_tolerance
        for persistence, _ in SCHEDULE
    )
    crossover_scale_separation = bool(
        np.all(np.diff(sampled) >= 0.0)
        and sampled_to_mean[-1] < sampled_to_mean[0]
        and np.all(np.diff(spectral_to_mean) < 0.0)
    )
    exponent_improvement = bool(
        high.mean_length_ratio_power_error
        < low.mean_length_ratio_power_error
    )
    tail_approach = bool(
        high.right_relative_tail_error < high.left_relative_tail_error
    )
    gates = {
        "finite_roots": refinement.finite_roots_converged,
        "tails_normalizable": refinement.tails_normalizable,
        "physical_crossings": refinement.physical_crossings,
        "modal_cutoff_converged": refinement.modal_cutoff_converged,
        "fractionation_modal_converged": fractionation_modal_converged,
        "reconstruction_closed": reconstruction_closed,
        "relative_enrichment": relative_enrichment,
        "crossover_scale_separation": crossover_scale_separation,
        "mean_ratio_exponent": high.exponent_bound_satisfied,
        "exponent_improvement": exponent_improvement,
        "relative_tail_approach": tail_approach,
        "parent_branch_closed": parent_branch.closed,
    }
    for name, passed in gates.items():
        print(f"{name}={str(passed).lower()}")
    print(f"prefactors_converged={str(high.prefactors_converged).lower()}")
    if not all(gates.values()):
        raise SystemExit("check=failed")
    print(
        "check=passed: mean-ratio exponent converged; "
        "crossover scale separation verified"
    )


if __name__ == "__main__":
    main()

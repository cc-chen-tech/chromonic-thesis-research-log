#!/usr/bin/env python3
"""Reproduce exact-length high-persistence WLC binodal powers."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    continue_chapter5_wlc_infinite_rigid_refinement,
    evaluate_chapter5_wlc_infinite_rigid_effective_powers,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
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


def main() -> None:
    basis = even_legendre_wlc_basis(18, 192)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004] + [0.0] * (len(basis.degrees) - 5)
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
    nematic = finite.result.nematic.result
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=SCHEDULE,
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
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    modal_error_by_persistence = {
        persistence: refinement.modal_errors[index]
        for index, (persistence, _) in enumerate(SCHEDULE)
    }
    print(
        "lp degree rho_I rho_N mean_N S_N delta modal_error "
        "rho_scaled mean_scaled delta_scaled defect_scaled delta_mean crossing"
    )
    final_degrees = []
    for point in refinement.points:
        state = point.root.result.nematic.result.state
        persistence = point.persistence_length
        is_final = point.maximum_degree == dict(SCHEDULE)[persistence][-1]
        if is_final:
            final_degrees.append(point.maximum_degree)
        print(
            f"{persistence:.12g} {point.maximum_degree:d} "
            f"{point.isotropic_molecular_density:.12g} "
            f"{point.nematic_molecular_density:.12g} "
            f"{point.nematic_mean_length:.12g} "
            f"{state.total_order_parameter:.12g} "
            f"{point.tail_gap:.12g} "
            f"{modal_error_by_persistence[persistence]:.12g} "
            f"{point.nematic_molecular_density/persistence**0.2:.12g} "
            f"{point.nematic_mean_length/persistence**0.5:.12g} "
            f"{point.tail_gap*persistence**0.5:.12g} "
            f"{point.order_parameter_defect*persistence**0.8:.12g} "
            f"{point.tail_gap*point.nematic_mean_length:.12g} "
            f"{point.root.transition_direction}"
        )

    low = evaluate_chapter5_wlc_infinite_rigid_effective_powers(
        refinement,
        left_persistence_length=30.0,
        right_persistence_length=100.0,
    )
    high = evaluate_chapter5_wlc_infinite_rigid_effective_powers(
        refinement,
        left_persistence_length=100.0,
        right_persistence_length=300.0,
    )
    for label, powers in (("30_to_100", low), ("100_to_300", high)):
        print(
            f"window={label} density_power={powers.density_power:.12g} "
            f"mean_power={powers.mean_length_power:.12g} "
            f"delta_power={powers.tail_gap_power:.12g} "
            f"defect_power={powers.order_defect_power:.12g} "
            f"status={powers.status}"
        )
    print(
        f"asym_rho_amplitude={asymptote.nematic_density_amplitude:.12g} "
        f"asym_mean_amplitude={asymptote.mean_length_amplitude:.12g} "
        f"asym_delta_amplitude={asymptote.tail_gap_amplitude:.12g} "
        f"asym_defect_amplitude={asymptote.order_defect_amplitude:.12g}"
    )
    exponent_improvement = bool(
        high.density_power_error < low.density_power_error
        and high.mean_length_power_error < low.mean_length_power_error
        and high.tail_gap_power_error < low.tail_gap_power_error
    )
    prescribed_angular_schedule_grows = bool(
        np.all(np.diff(final_degrees) >= 0) and final_degrees[-1] > final_degrees[0]
    )
    pointwise_regularization = bool(
        all(point.tail_gap > 0.0 for point in refinement.points)
    )
    print(f"finite_roots={str(refinement.finite_roots_converged).lower()}")
    print(f"tails_normalizable={str(refinement.tails_normalizable).lower()}")
    print(f"physical_crossings={str(refinement.physical_crossings).lower()}")
    print(f"modal_cutoff_converged={str(refinement.modal_cutoff_converged).lower()}")
    print(f"high_window_exponents={str(high.exponent_bounds_satisfied).lower()}")
    print(f"exponent_improvement={str(exponent_improvement).lower()}")
    print(f"pointwise_regularization={str(pointwise_regularization).lower()}")
    print(
        "prescribed_angular_schedule_grows="
        f"{str(prescribed_angular_schedule_grows).lower()}"
    )
    print(f"prefactors_converged={str(high.prefactors_converged).lower()}")
    failure = not all(
        (
            refinement.finite_roots_converged,
            refinement.tails_normalizable,
            refinement.physical_crossings,
            refinement.modal_cutoff_converged,
            high.exponent_bounds_satisfied,
            exponent_improvement,
            pointwise_regularization,
        )
    )
    if failure:
        raise SystemExit("check=failed")
    print("check=passed: exponents converged; prefactors remain preasymptotic")


if __name__ == "__main__":
    main()

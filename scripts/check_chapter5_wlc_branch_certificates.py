#!/usr/bin/env python3
"""Check local uniqueness and fail-closed bounded branch coverage."""

from __future__ import annotations

import numpy as np

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_branch_certificates import (
    Chapter5WLCBoundedPhysicalDomain,
    certify_chapter5_wlc_convex_hull,
    certify_chapter5_wlc_rigid_branch_atlas,
    enumerate_chapter5_wlc_bounded_branches,
    evaluate_chapter5_wlc_full_coexistence_vector,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    continue_chapter5_wlc_infinite_rigid_refinement,
)


def _format_marker_number(value: float) -> str:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("evidence marker bounds must be finite")
    return f"{number:.12g}"


def _bounded_search_coordinate_box_marker(
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
) -> str:
    lower = np.asarray(lower_bounds, dtype=float)
    upper = np.asarray(upper_bounds, dtype=float)
    if lower.ndim != 1 or lower.shape != upper.shape or lower.size < 5:
        raise ValueError("bounded search coordinates have an invalid shape")
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        raise ValueError("bounded search coordinates must be finite")
    if np.any(lower >= upper):
        raise ValueError("bounded search coordinate intervals must be nonempty")
    higher_lower = lower[3:-1]
    higher_upper = upper[3:-1]
    if (
        higher_lower.size == 0
        or not np.all(higher_lower == higher_lower[0])
        or not np.all(higher_upper == higher_upper[0])
    ):
        raise ValueError(
            "higher-mode coordinate bounds must share one reported interval"
        )
    return (
        f"rho_I:[{_format_marker_number(lower[0])},"
        f"{_format_marker_number(upper[0])}],"
        f"rho_N:[{_format_marker_number(lower[1])},"
        f"{_format_marker_number(upper[1])}],"
        f"w2:[{_format_marker_number(lower[2])},"
        f"{_format_marker_number(upper[2])}],"
        f"higher_w:[{_format_marker_number(higher_lower[0])},"
        f"{_format_marker_number(higher_upper[0])}],"
        f"lambda:[{_format_marker_number(lower[-1])},"
        f"{_format_marker_number(upper[-1])}]"
    )


def _bounded_physical_filter_marker(
    physical_filter: Chapter5WLCBoundedPhysicalDomain,
) -> str:
    order_lower, order_upper = physical_filter.nematic_order_bounds
    tail_gap = physical_filter.minimum_tail_gap
    values = np.asarray([order_lower, order_upper, tail_gap], dtype=float)
    if np.any(~np.isfinite(values)):
        raise ValueError("bounded physical filter values must be finite")
    if not 0.0 <= order_lower < order_upper <= 1.0:
        raise ValueError("nematic-order filter bounds are invalid")
    if tail_gap <= 0.0:
        raise ValueError("tail-gap filter must be positive")
    return (
        f"S_N:[{_format_marker_number(order_lower)},"
        f"{_format_marker_number(order_upper)}),"
        f"tail_gap:[{_format_marker_number(tail_gap)},inf)"
    )


def main() -> None:
    schedule = CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    seed_basis = even_legendre_wlc_basis(18, 192)
    finite = solve_chapter5_wlc_coexistence(
        basis=seed_basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004]
            + [0.0] * (len(seed_basis.degrees) - 5)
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
        raise SystemExit("check=failed: finite seed")
    finite_nematic = finite.result.nematic.result
    refinement = continue_chapter5_wlc_infinite_rigid_refinement(
        schedule=schedule,
        initial_persistence_length=10.0,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=finite_nematic.state.field_coefficients,
        initial_lambda_effective=finite_nematic.lambda_effective,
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
    atlas = certify_chapter5_wlc_rigid_branch_atlas(refinement)
    print(
        "lp degree residual sigma_min condition jacobian_step_error "
        "angular_error tail_I_gap tail_N_gap certified"
    )
    for certificate, (_, degrees) in zip(atlas.certificates, schedule):
        print(
            f"{certificate.persistence_length:.12g} {degrees[-1]:d} "
            f"{certificate.max_abs_residual:.12g} "
            f"{certificate.minimum_singular_value:.12g} "
            f"{certificate.condition_number:.12g} "
            f"{certificate.jacobian_step_error:.12g} "
            f"{certificate.angular_error:.12g} "
            f"{certificate.isotropic_tail_gap:.12g} "
            f"{certificate.nematic_tail_gap:.12g} "
            f"{str(certificate.certified).lower()}"
        )

    baseline_point = next(
        point
        for point in refinement.points
        if point.persistence_length == 10.0
        and point.maximum_degree == schedule[0][1][-1]
    )
    baseline_root = baseline_point.root.result
    baseline_phase = baseline_root.nematic.result
    basis = even_legendre_wlc_basis(schedule[0][1][-1], 192)
    center = np.concatenate(
        [
            [
                baseline_root.isotropic_molecular_density,
                baseline_root.nematic_molecular_density,
            ],
            baseline_phase.state.field_coefficients,
            [baseline_phase.lambda_effective],
        ]
    )
    field_count = len(basis.degrees) - 1
    lower = np.concatenate(
        [[1.0, 2.0, -3.0], np.full(field_count - 1, -1.0), [0.05]]
    )
    upper = np.concatenate(
        [[2.2, 3.5, -0.05], np.full(field_count - 1, 1.0), [5.0]]
    )

    def residual(vector: np.ndarray) -> np.ndarray:
        return evaluate_chapter5_wlc_full_coexistence_vector(
            basis=basis,
            variable_vector=vector,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        ).residual_vector

    seeds = []
    for density_shift, amplitude_scale in (
        (-0.05, 0.9),
        (0.0, 1.0),
        (0.05, 1.1),
        (0.1, 0.8),
    ):
        candidate = center.copy()
        candidate[0] += density_shift
        candidate[1] -= density_shift
        candidate[2] *= amplitude_scale
        seeds.append(candidate)
    bounded = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=residual,
        residual_interval_evaluator=None,
        jacobian_interval_evaluator=None,
        lower_bounds=lower,
        upper_bounds=upper,
        initial_seeds=tuple(seeds),
        residual_tolerance=3e-5,
    )

    def free_energy(vector: np.ndarray) -> float:
        return evaluate_chapter5_wlc_full_coexistence_vector(
            basis=basis,
            variable_vector=vector,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        ).nematic.state.free_energy_density

    hull = certify_chapter5_wlc_convex_hull(bounded, free_energy)
    physical_candidates = 0
    physical_domain = Chapter5WLCBoundedPhysicalDomain()
    for candidate in bounded.candidates:
        state = evaluate_chapter5_wlc_full_coexistence_vector(
            basis=basis,
            variable_vector=candidate.variable_vector,
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=10.0,
        )
        if physical_domain.contains(state):
            physical_candidates += 1

    print(f"atlas_minimum_overlap={atlas.minimum_overlap:.12g}")
    print(f"atlas_uncovered_intervals={len(atlas.uncovered_log_intervals)}")
    print(
        "atlas_geometric_coverage_complete="
        f"{str(atlas.geometric_coverage_complete).lower()}"
    )
    print(
        "atlas_neighborhood_radii_certified="
        f"{str(atlas.neighborhood_radii_certified).lower()}"
    )
    print(f"bounded_multistart_candidates={len(bounded.candidates)}")
    print(f"bounded_physical_candidates={physical_candidates}")
    print("bounded_arithmetic=float64_diagnostic")
    print(
        "bounded_search_coordinate_box="
        + _bounded_search_coordinate_box_marker(lower, upper)
    )
    print(
        "bounded_physical_filter="
        + _bounded_physical_filter_marker(physical_domain)
    )
    print(f"bounded_unresolved_cells={len(bounded.unresolved_cells)}")
    print("bounded_distinct_branch_count_available=false")
    print("bounded_extra_branches=unavailable")
    print(f"bounded_status={bounded.status}")
    print(f"convex_hull_status={hull.status}")

    gates = {
        "finite_roots": refinement.finite_roots_converged,
        "local_points_certified": atlas.all_local_branches_certified,
        "sampled_atlas_geometrically_covered": (
            atlas.geometric_coverage_complete and atlas.minimum_overlap > 0.0
        ),
        "uniform_local_uniqueness": atlas.coverage_complete,
        "local_claim_fail_closed": (
            atlas.geometric_coverage_complete
            and not atlas.neighborhood_radii_certified
            and not atlas.coverage_complete
            and atlas.status == "local_branch_atlas_radius_unverified"
        ),
        "bounded_multistart_finds_physical_candidates": (
            physical_candidates >= 1
        ),
        "bounded_interval_extension_available": False,
        "bounded_global_uniqueness": hull.certified_unique_global_minimum,
        "bounded_claim_fail_closed": (
            not bounded.coverage_complete
            and not hull.certified_unique_global_minimum
            and bounded.status == "interval_extension_unavailable"
        ),
    }
    for name, passed in gates.items():
        print(f"{name}={str(passed).lower()}")
    required = (
        gates["finite_roots"],
        gates["local_points_certified"],
        gates["sampled_atlas_geometrically_covered"],
        gates["local_claim_fail_closed"],
        not gates["uniform_local_uniqueness"],
        gates["bounded_multistart_finds_physical_candidates"],
        gates["bounded_claim_fail_closed"],
        not gates["bounded_interval_extension_available"],
        not gates["bounded_global_uniqueness"],
    )
    if not all(required):
        raise SystemExit("check=failed")
    print(
        "check=passed: sampled local roots certified; uniform and bounded claims fail closed"
    )


if __name__ == "__main__":
    main()

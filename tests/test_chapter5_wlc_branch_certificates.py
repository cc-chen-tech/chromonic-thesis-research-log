import numpy as np
from dataclasses import replace
import pytest

from chromonic.chapter5_wlc import (
    even_legendre_wlc_basis,
    solve_chapter5_wlc_coexistence,
)
from chromonic.chapter5_wlc_branch_certificates import (
    _certify_square_root,
    assemble_chapter5_wlc_branch_atlas,
    certify_chapter5_wlc_convex_hull,
    certify_chapter5_wlc_local_branch,
    enumerate_chapter5_wlc_bounded_branches,
    evaluate_chapter5_wlc_full_coexistence,
)
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)


def _baseline_root():
    basis = even_legendre_wlc_basis(12, 96)
    finite = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 41, dtype=float),
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.36,
        initial_field_coefficients=np.array(
            [-1.2, 0.1, -0.02, 0.004, 0.0, 0.0]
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
        azimuth_points=96,
    )
    seed = finite.result.nematic.result
    root = solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=(
            finite.result.isotropic_molecular_density
        ),
        initial_nematic_molecular_density=finite.result.nematic_molecular_density,
        initial_field_coefficients=seed.state.field_coefficients,
        initial_lambda_effective=seed.lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=80,
        coexistence_max_iterations=100,
    )
    assert finite.converged and root.converged
    return basis, root


def test_full_coexistence_jacobian_certifies_baseline_local_branch():
    basis, root = _baseline_root()
    state = evaluate_chapter5_wlc_full_coexistence(
        basis=basis,
        coexistence_root=root,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    certificate = certify_chapter5_wlc_local_branch(
        basis=basis,
        coexistence_root=root,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_error=1e-5,
        angular_tolerance=5e-4,
    )

    assert state.residual_vector.shape == state.variable_vector.shape
    assert state.max_abs_residual < 2e-9
    assert certificate.certified
    assert certificate.residual_closed
    assert certificate.jacobian_nonsingular
    assert certificate.jacobian_step_converged
    assert certificate.angular_error_converged
    assert certificate.tails_normalizable
    assert certificate.minimum_singular_value > 1e-4
    assert certificate.condition_number < 1e6
    assert np.all(np.isfinite(certificate.log_persistence_tangent))


def test_generic_root_certificate_fails_closed_at_fold_and_repeated_root():
    simple = _certify_square_root(
        residual_evaluator=lambda vector: np.array([vector[0] - 1.0]),
        variable_vector=np.array([1.0]),
    )
    fold = _certify_square_root(
        residual_evaluator=lambda vector: np.array([vector[0] ** 2]),
        variable_vector=np.array([0.0]),
    )
    repeated = _certify_square_root(
        residual_evaluator=lambda vector: np.array(
            [vector[0] ** 3, vector[1] ** 2]
        ),
        variable_vector=np.array([0.0, 0.0]),
    )

    assert simple.certified
    assert not fold.certified
    assert not fold.jacobian_nonsingular
    assert fold.status == "singular_jacobian"
    assert not repeated.certified
    assert repeated.minimum_singular_value == 0.0


def test_branch_atlas_requires_certified_overlapping_neighborhoods():
    basis, root = _baseline_root()
    certificate = certify_chapter5_wlc_local_branch(
        basis=basis,
        coexistence_root=root,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_error=1e-5,
        angular_tolerance=5e-4,
    )
    middle = replace(certificate, persistence_length=20.0)
    right = replace(certificate, persistence_length=30.0)
    covered = assemble_chapter5_wlc_branch_atlas(
        certificates=(certificate, middle, right),
        log_neighborhood_half_widths=(0.4, 0.4, 0.3),
        minimum_persistence_length=10.0,
        maximum_persistence_length=30.0,
        neighborhood_radius_certificates=(True, True, True),
    )
    gap = assemble_chapter5_wlc_branch_atlas(
        certificates=(certificate, middle, right),
        log_neighborhood_half_widths=(0.1, 0.1, 0.1),
        minimum_persistence_length=10.0,
        maximum_persistence_length=30.0,
        neighborhood_radius_certificates=(True, True, True),
    )
    uncertified = assemble_chapter5_wlc_branch_atlas(
        certificates=(
            certificate,
            replace(certificate, persistence_length=20.0, certified=False),
            right,
        ),
        log_neighborhood_half_widths=(0.4, 0.4, 0.3),
        minimum_persistence_length=10.0,
        maximum_persistence_length=30.0,
        neighborhood_radius_certificates=(True, True, True),
    )

    assert covered.coverage_complete
    assert covered.all_local_branches_certified
    assert covered.minimum_overlap > 0.0
    assert covered.status == "local_branch_atlas_covered"
    assert not gap.coverage_complete
    assert gap.uncovered_log_intervals
    assert gap.status == "local_branch_atlas_has_gaps"
    assert not uncertified.coverage_complete
    assert not uncertified.all_local_branches_certified
    assert uncertified.status == "local_branch_atlas_uncertified_point"


def _square_interval(lower, upper):
    if lower <= 0.0 <= upper:
        return 0.0, max(lower * lower, upper * upper)
    values = (lower * lower, upper * upper)
    return min(values), max(values)


def test_bounded_interval_atlas_finds_disconnected_simple_branches():
    def residual(vector):
        return np.array([vector[0] ** 2 - 1.0])

    def residual_interval(lower, upper):
        square_lower, square_upper = _square_interval(lower[0], upper[0])
        return np.array([square_lower - 1.0]), np.array([square_upper - 1.0])

    def jacobian_interval(lower, upper):
        return np.array([[2.0 * lower[0]]]), np.array([[2.0 * upper[0]]])

    enumeration = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=residual,
        residual_interval_evaluator=residual_interval,
        jacobian_interval_evaluator=jacobian_interval,
        lower_bounds=np.array([-2.1]),
        upper_bounds=np.array([2.1]),
        maximum_subdivision_depth=12,
    )
    hull = certify_chapter5_wlc_convex_hull(
        enumeration=enumeration,
        potential_evaluator=lambda vector: float((vector[0] + 1.0) ** 2),
    )

    roots = sorted(candidate.variable_vector[0] for candidate in enumeration.candidates)
    assert not enumeration.coverage_complete
    assert not enumeration.extra_branches_found
    assert np.allclose(roots, [-1.0, 1.0], atol=1e-7)
    assert not hull.coverage_complete
    assert not any(
        candidate.interval_enclosed for candidate in enumeration.candidates
    )
    assert enumeration.status == "floating_interval_diagnostic_not_rigorous"
    assert not hull.certified_unique_global_minimum
    assert hull.stable_candidate_indices == (0,)
    assert hull.status == "convex_hull_coverage_incomplete"


def test_close_distinct_roots_are_not_merged_by_user_deduplication_tolerance():
    separation = 4.0e-7

    def residual(vector):
        return np.array(
            [(vector[0] - separation) * (vector[0] + separation)]
        )

    enumeration = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=residual,
        residual_interval_evaluator=lambda lower, upper: (
            np.array([-1.0]),
            np.array([1.0]),
        ),
        jacobian_interval_evaluator=lambda lower, upper: (
            np.array([[2.0 * lower[0]]]),
            np.array([[2.0 * upper[0]]]),
        ),
        lower_bounds=np.array([-1.0e-6]),
        upper_bounds=np.array([1.0e-6]),
        initial_seeds=(
            np.array([-separation]),
            np.array([separation]),
        ),
        maximum_subdivision_depth=0,
        root_deduplication_tolerance=1.0e-6,
    )

    roots = sorted(
        candidate.variable_vector[0]
        for candidate in enumeration.candidates
    )
    assert roots == pytest.approx([-separation, separation], abs=1e-14)
    assert len(enumeration.candidates) == 2
    assert not enumeration.extra_branches_found
    assert not enumeration.coverage_complete
    assert not any(
        candidate.interval_enclosed for candidate in enumeration.candidates
    )
    assert enumeration.status == "floating_interval_diagnostic_not_rigorous"


def test_float_interval_callbacks_can_never_issue_a_rigorous_unique_status():
    enumeration = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=lambda vector: np.array([vector[0] - 0.25]),
        residual_interval_evaluator=lambda lower, upper: (
            np.array([lower[0] - 0.25]),
            np.array([upper[0] - 0.25]),
        ),
        jacobian_interval_evaluator=lambda lower, upper: (
            np.array([[1.0]]),
            np.array([[1.0]]),
        ),
        lower_bounds=np.array([0.0]),
        upper_bounds=np.array([1.0]),
        initial_seeds=(np.array([0.25]),),
        maximum_subdivision_depth=2,
    )

    assert len(enumeration.candidates) >= 1
    assert not any(
        candidate.interval_enclosed for candidate in enumeration.candidates
    )
    assert not enumeration.coverage_complete
    assert enumeration.status == "floating_interval_diagnostic_not_rigorous"
    assert enumeration.status != "bounded_unique_branch_enclosed"


def test_bounded_interval_atlas_fails_closed_for_repeated_root_or_missing_bounds():
    repeated = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=lambda vector: np.array([vector[0] ** 2]),
        residual_interval_evaluator=lambda lower, upper: (
            np.array([_square_interval(lower[0], upper[0])[0]]),
            np.array([_square_interval(lower[0], upper[0])[1]]),
        ),
        jacobian_interval_evaluator=lambda lower, upper: (
            np.array([[2.0 * lower[0]]]),
            np.array([[2.0 * upper[0]]]),
        ),
        lower_bounds=np.array([-1.1]),
        upper_bounds=np.array([1.1]),
        maximum_subdivision_depth=8,
    )
    missing_interval_extension = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=lambda vector: np.array([vector[0] - 0.2]),
        residual_interval_evaluator=None,
        jacobian_interval_evaluator=None,
        lower_bounds=np.array([-1.0]),
        upper_bounds=np.array([1.0]),
        maximum_subdivision_depth=4,
    )
    outside_seed = enumerate_chapter5_wlc_bounded_branches(
        residual_evaluator=lambda vector: np.array([vector[0] - 2.0]),
        residual_interval_evaluator=None,
        jacobian_interval_evaluator=None,
        lower_bounds=np.array([-1.0]),
        upper_bounds=np.array([1.0]),
        initial_seeds=(np.array([2.0]),),
    )

    assert not repeated.coverage_complete
    assert repeated.unresolved_cells
    assert repeated.status == "floating_interval_diagnostic_not_rigorous"
    assert not missing_interval_extension.coverage_complete
    assert missing_interval_extension.status == "interval_extension_unavailable"
    assert not outside_seed.candidates

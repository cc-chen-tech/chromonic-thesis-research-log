"""Local nondegeneracy certificates for the Chapter 5 WLC binodal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCBasis, even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteCoexistenceRoot,
    Chapter5WLCInfiniteIsotropicState,
    Chapter5WLCInfinitePhaseResidual,
    evaluate_chapter5_wlc_infinite_isotropic_state,
    evaluate_chapter5_wlc_infinite_phase_residual,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    Chapter5WLCInfiniteRigidRefinement,
)


@dataclass(frozen=True)
class Chapter5WLCNumericalRootCertificate:
    """Finite-difference nondegeneracy evidence for one square residual."""

    variable_vector: np.ndarray
    residual_vector: np.ndarray
    jacobian: np.ndarray
    singular_values: np.ndarray
    max_abs_residual: float
    minimum_singular_value: float
    condition_number: float
    jacobian_step_error: float
    residual_closed: bool
    jacobian_nonsingular: bool
    jacobian_step_converged: bool
    certified: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCFullCoexistenceResidual:
    """Full square I-N residual before eliminating any nematic field mode."""

    variable_vector: np.ndarray
    isotropic: Chapter5WLCInfiniteIsotropicState
    nematic: Chapter5WLCInfinitePhaseResidual
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tails_normalizable: bool


@dataclass(frozen=True)
class Chapter5WLCLocalBranchCertificate:
    """Conditional implicit-function certificate at one WLC binodal point."""

    persistence_length: float
    variable_vector: np.ndarray
    residual_vector: np.ndarray
    jacobian: np.ndarray
    singular_values: np.ndarray
    max_abs_residual: float
    minimum_singular_value: float
    condition_number: float
    jacobian_step_error: float
    log_persistence_tangent: np.ndarray
    isotropic_tail_gap: float
    nematic_tail_gap: float
    angular_error: float
    angular_tolerance: float
    residual_closed: bool
    jacobian_nonsingular: bool
    jacobian_step_converged: bool
    angular_error_converged: bool
    tails_normalizable: bool
    certified: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCBranchAtlas:
    """Overlapping numerical IFT neighborhoods along one persistence branch."""

    certificates: tuple[Chapter5WLCLocalBranchCertificate, ...]
    log_neighborhood_intervals: tuple[tuple[float, float], ...]
    uncovered_log_intervals: tuple[tuple[float, float], ...]
    minimum_persistence_length: float
    maximum_persistence_length: float
    minimum_overlap: float
    all_local_branches_certified: bool
    geometric_coverage_complete: bool
    neighborhood_radii_certified: bool
    coverage_complete: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCBoundedBranchCandidate:
    """One numerical simple-root candidate in a bounded search domain."""

    variable_vector: np.ndarray
    root_certificate: Chapter5WLCNumericalRootCertificate
    interval_enclosed: bool


@dataclass(frozen=True)
class Chapter5WLCBoundedSearchCell:
    """One excluded, root-enclosed, or unresolved interval box."""

    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    depth: int
    status: str
    candidate_index: int | None


@dataclass(frozen=True)
class Chapter5WLCBoundedBranchEnumeration:
    """Fail-closed numerical subdivision diagnostic on a compact domain."""

    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    candidates: tuple[Chapter5WLCBoundedBranchCandidate, ...]
    cells: tuple[Chapter5WLCBoundedSearchCell, ...]
    unresolved_cells: tuple[Chapter5WLCBoundedSearchCell, ...]
    coverage_complete: bool
    extra_branches_found: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCConvexHullCertificate:
    """Fail-closed global verdict plus numerical root-center potentials."""

    candidate_potentials: tuple[float, ...]
    stable_candidate_indices: tuple[int, ...]
    coverage_complete: bool
    certified_unique_global_minimum: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCBoundedPhysicalDomain:
    """Declared compact observable domain for the Chapter 5 branch search."""

    isotropic_density_bounds: tuple[float, float] = (1.0, 2.2)
    nematic_density_bounds: tuple[float, float] = (2.0, 3.5)
    nematic_order_bounds: tuple[float, float] = (0.3, 0.999)
    minimum_tail_gap: float = 0.02

    def contains(self, point: Chapter5WLCFullCoexistenceResidual) -> bool:
        order = point.nematic.state.total_order_parameter
        tail_gap = -point.nematic.state.spectral_population.tail_exponent
        return bool(
            self.isotropic_density_bounds[0]
            <= point.variable_vector[0]
            <= self.isotropic_density_bounds[1]
            and self.nematic_density_bounds[0]
            <= point.variable_vector[1]
            <= self.nematic_density_bounds[1]
            and self.nematic_order_bounds[0]
            <= order
            < self.nematic_order_bounds[1]
            and tail_gap >= self.minimum_tail_gap
        )


def assemble_chapter5_wlc_branch_atlas(
    certificates: tuple[Chapter5WLCLocalBranchCertificate, ...],
    log_neighborhood_half_widths: tuple[float, ...],
    minimum_persistence_length: float,
    maximum_persistence_length: float,
    neighborhood_radius_certificates: tuple[bool, ...] | None = None,
) -> Chapter5WLCBranchAtlas:
    """Assemble and fail closed on every gap in a declared log-lp cover."""

    if not certificates or len(certificates) != len(log_neighborhood_half_widths):
        raise ValueError("atlas certificates and half widths must be nonempty and paired")
    if neighborhood_radius_certificates is None:
        radius_certificates = (False,) * len(certificates)
    else:
        radius_certificates = tuple(neighborhood_radius_certificates)
        if len(radius_certificates) != len(certificates):
            raise ValueError("atlas radius certificates have the wrong length")
    lower_persistence = float(minimum_persistence_length)
    upper_persistence = float(maximum_persistence_length)
    if not 0.0 < lower_persistence < upper_persistence:
        raise ValueError("atlas persistence bounds must be positive and increasing")
    centers = np.array(
        [np.log(certificate.persistence_length) for certificate in certificates],
        dtype=float,
    )
    widths = np.asarray(log_neighborhood_half_widths, dtype=float)
    if np.any(~np.isfinite(centers)) or np.any(np.diff(centers) <= 0.0):
        raise ValueError("atlas certificate persistence lengths must increase")
    if np.any(~np.isfinite(widths)) or np.any(widths <= 0.0):
        raise ValueError("atlas half widths must be finite and positive")
    lower = float(np.log(lower_persistence))
    upper = float(np.log(upper_persistence))
    intervals = tuple(
        (
            max(lower, float(center - width)),
            min(upper, float(center + width)),
        )
        for center, width in zip(centers, widths)
    )
    gaps: list[tuple[float, float]] = []
    cursor = lower
    for left, right in intervals:
        if left > cursor:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < upper:
        gaps.append((cursor, upper))
    overlaps = tuple(
        intervals[index][1] - intervals[index + 1][0]
        for index in range(len(intervals) - 1)
    )
    minimum_overlap = float(min(overlaps)) if overlaps else 0.0
    all_certified = all(certificate.certified for certificate in certificates)
    geometric_coverage = bool(
        not gaps and intervals[0][0] <= lower and intervals[-1][1] >= upper
    )
    radii_certified = all(radius_certificates)
    coverage = bool(all_certified and geometric_coverage and radii_certified)
    if not all_certified:
        status = "local_branch_atlas_uncertified_point"
    elif not geometric_coverage:
        status = "local_branch_atlas_has_gaps"
    elif not radii_certified:
        status = "local_branch_atlas_radius_unverified"
    else:
        status = "local_branch_atlas_covered"
    return Chapter5WLCBranchAtlas(
        certificates=tuple(certificates),
        log_neighborhood_intervals=intervals,
        uncovered_log_intervals=tuple(gaps),
        minimum_persistence_length=lower_persistence,
        maximum_persistence_length=upper_persistence,
        minimum_overlap=minimum_overlap,
        all_local_branches_certified=bool(all_certified),
        geometric_coverage_complete=geometric_coverage,
        neighborhood_radii_certified=bool(radii_certified),
        coverage_complete=coverage,
        status=status,
    )


def _damped_newton_in_box(
    residual_evaluator: Callable[[np.ndarray], np.ndarray],
    seed: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    residual_tolerance: float,
    finite_difference_step: float,
    maximum_iterations: int = 40,
) -> np.ndarray | None:
    vector = np.asarray(seed, dtype=float).copy()
    if (
        vector.shape != lower_bounds.shape
        or np.any(~np.isfinite(vector))
        or np.any(vector <= lower_bounds)
        or np.any(vector >= upper_bounds)
    ):
        return None
    for _ in range(maximum_iterations):
        try:
            residual = np.asarray(residual_evaluator(vector), dtype=float)
        except (ValueError, RuntimeError):
            return None
        if residual.shape != vector.shape or np.any(~np.isfinite(residual)):
            return None
        norm = float(np.max(np.abs(residual)))
        if norm < residual_tolerance:
            return vector
        try:
            jacobian = _scaled_central_jacobian(
                residual_evaluator,
                vector,
                finite_difference_step,
            )
        except (ValueError, RuntimeError):
            return None
        delta = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        if np.any(~np.isfinite(delta)) or np.linalg.norm(delta) == 0.0:
            return None
        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = vector + damping * delta
            if np.any(candidate <= lower_bounds) or np.any(candidate >= upper_bounds):
                damping *= 0.5
                continue
            try:
                candidate_residual = np.asarray(
                    residual_evaluator(candidate),
                    dtype=float,
                )
            except (ValueError, RuntimeError):
                damping *= 0.5
                continue
            if np.max(np.abs(candidate_residual)) < norm:
                vector = candidate
                accepted = True
                break
            damping *= 0.5
        if not accepted:
            return None
    return None


def _fixed_times_interval(
    fixed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    result_lower = np.zeros((fixed.shape[0], lower.shape[1]), dtype=float)
    result_upper = np.zeros_like(result_lower)
    for row in range(fixed.shape[0]):
        for column in range(lower.shape[1]):
            for inner in range(fixed.shape[1]):
                coefficient = fixed[row, inner]
                left = coefficient * lower[inner, column]
                right = coefficient * upper[inner, column]
                result_lower[row, column] += min(left, right)
                result_upper[row, column] += max(left, right)
    return result_lower, result_upper


def _interval_matrix_times_vector(
    matrix_lower: np.ndarray,
    matrix_upper: np.ndarray,
    vector_lower: np.ndarray,
    vector_upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    result_lower = np.zeros(matrix_lower.shape[0], dtype=float)
    result_upper = np.zeros_like(result_lower)
    for row in range(matrix_lower.shape[0]):
        for inner in range(matrix_lower.shape[1]):
            products = (
                matrix_lower[row, inner] * vector_lower[inner],
                matrix_lower[row, inner] * vector_upper[inner],
                matrix_upper[row, inner] * vector_lower[inner],
                matrix_upper[row, inner] * vector_upper[inner],
            )
            result_lower[row] += min(products)
            result_upper[row] += max(products)
    return result_lower, result_upper


def _krawczyk_subset(
    residual_evaluator: Callable[[np.ndarray], np.ndarray],
    jacobian_interval_evaluator: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ],
    root: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    finite_difference_step: float,
) -> bool:
    center_jacobian = _scaled_central_jacobian(
        residual_evaluator,
        root,
        finite_difference_step,
    )
    try:
        inverse = np.linalg.inv(center_jacobian)
    except np.linalg.LinAlgError:
        return False
    jacobian_lower, jacobian_upper = jacobian_interval_evaluator(
        lower_bounds,
        upper_bounds,
    )
    jacobian_lower = np.asarray(jacobian_lower, dtype=float)
    jacobian_upper = np.asarray(jacobian_upper, dtype=float)
    if (
        jacobian_lower.shape != center_jacobian.shape
        or jacobian_upper.shape != center_jacobian.shape
        or np.any(jacobian_lower > jacobian_upper)
    ):
        raise ValueError("interval Jacobian enclosure has the wrong shape")
    product_lower, product_upper = _fixed_times_interval(
        inverse,
        jacobian_lower,
        jacobian_upper,
    )
    identity = np.eye(root.size)
    operator_lower = identity - product_upper
    operator_upper = identity - product_lower
    displacement_lower = lower_bounds - root
    displacement_upper = upper_bounds - root
    image_lower, image_upper = _interval_matrix_times_vector(
        operator_lower,
        operator_upper,
        displacement_lower,
        displacement_upper,
    )
    correction = root - inverse @ np.asarray(residual_evaluator(root), dtype=float)
    krawczyk_lower = correction + image_lower
    krawczyk_upper = correction + image_upper
    return bool(
        np.all(krawczyk_lower > lower_bounds)
        and np.all(krawczyk_upper < upper_bounds)
    )


def enumerate_chapter5_wlc_bounded_branches(
    residual_evaluator: Callable[[np.ndarray], np.ndarray],
    residual_interval_evaluator: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ]
    | None,
    jacobian_interval_evaluator: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ]
    | None,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    *,
    initial_seeds: tuple[np.ndarray, ...] = (),
    maximum_subdivision_depth: int = 10,
    residual_tolerance: float = 1e-9,
    finite_difference_step: float = 1e-5,
    root_deduplication_tolerance: float = 1e-6,
) -> Chapter5WLCBoundedBranchEnumeration:
    """Search a bounded square residual without issuing interval claims.

    Every array in this implementation is binary64 NumPy data.  The optional
    lower/upper callbacks are useful subdivision diagnostics, but they do not
    provide directed outward rounding.  Consequently this function never
    promotes ``interval_enclosed`` or ``coverage_complete``.  A future
    rigorous backend must use a separate Arb/interval API.
    """

    lower = np.asarray(lower_bounds, dtype=float)
    upper = np.asarray(upper_bounds, dtype=float)
    if (
        lower.ndim != 1
        or lower.shape != upper.shape
        or lower.size == 0
        or np.any(~np.isfinite(lower))
        or np.any(~np.isfinite(upper))
        or np.any(lower >= upper)
    ):
        raise ValueError("bounded branch domain must be finite and ordered")
    if maximum_subdivision_depth < 0:
        raise ValueError("maximum_subdivision_depth must be nonnegative")
    if (
        not np.isfinite(root_deduplication_tolerance)
        or root_deduplication_tolerance <= 0.0
    ):
        raise ValueError("root_deduplication_tolerance must be positive")

    def same_numerical_root(first: np.ndarray, second: np.ndarray) -> bool:
        scale = max(
            1.0,
            float(np.linalg.norm(first, ord=np.inf)),
            float(np.linalg.norm(second, ord=np.inf)),
        )
        tolerance = 64.0 * np.finfo(float).eps * scale
        return bool(np.linalg.norm(first - second, ord=np.inf) <= tolerance)
    initial = Chapter5WLCBoundedSearchCell(
        lower_bounds=lower.copy(),
        upper_bounds=upper.copy(),
        depth=0,
        status="pending",
        candidate_index=None,
    )
    candidates: list[Chapter5WLCBoundedBranchCandidate] = []
    for seed in initial_seeds:
        root = _damped_newton_in_box(
            residual_evaluator,
            np.asarray(seed, dtype=float),
            lower,
            upper,
            residual_tolerance,
            finite_difference_step,
        )
        if root is None:
            continue
        certificate = _certify_square_root(
            residual_evaluator,
            root,
            residual_tolerance=residual_tolerance,
            finite_difference_step=finite_difference_step,
        )
        if not certificate.certified or any(
            same_numerical_root(candidate.variable_vector, root)
            for candidate in candidates
        ):
            continue
        candidates.append(
            Chapter5WLCBoundedBranchCandidate(
                variable_vector=root.copy(),
                root_certificate=certificate,
                interval_enclosed=False,
            )
        )
    if residual_interval_evaluator is None or jacobian_interval_evaluator is None:
        unresolved = Chapter5WLCBoundedSearchCell(
            lower_bounds=lower.copy(),
            upper_bounds=upper.copy(),
            depth=0,
            status="interval_extension_unavailable",
            candidate_index=None,
        )
        return Chapter5WLCBoundedBranchEnumeration(
            lower_bounds=lower.copy(),
            upper_bounds=upper.copy(),
            candidates=tuple(candidates),
            cells=(unresolved,),
            unresolved_cells=(unresolved,),
            coverage_complete=False,
            extra_branches_found=False,
            status="interval_extension_unavailable",
        )

    queue = [initial]
    completed: list[Chapter5WLCBoundedSearchCell] = []
    unresolved_cells: list[Chapter5WLCBoundedSearchCell] = []
    while queue:
        cell = queue.pop(0)
        residual_lower, residual_upper = residual_interval_evaluator(
            cell.lower_bounds,
            cell.upper_bounds,
        )
        residual_lower = np.asarray(residual_lower, dtype=float)
        residual_upper = np.asarray(residual_upper, dtype=float)
        if (
            residual_lower.shape != lower.shape
            or residual_upper.shape != lower.shape
            or np.any(residual_lower > residual_upper)
        ):
            raise ValueError("interval residual enclosure has the wrong shape")
        if np.any(residual_lower > 0.0) or np.any(residual_upper < 0.0):
            completed.append(
                Chapter5WLCBoundedSearchCell(
                    cell.lower_bounds,
                    cell.upper_bounds,
                    cell.depth,
                    "excluded_by_residual_interval",
                    None,
                )
            )
            continue

        center = 0.5 * (cell.lower_bounds + cell.upper_bounds)
        root = _damped_newton_in_box(
            residual_evaluator,
            center,
            cell.lower_bounds,
            cell.upper_bounds,
            residual_tolerance,
            finite_difference_step,
        )
        root_certificate = None
        enclosed = False
        if root is not None:
            root_certificate = _certify_square_root(
                residual_evaluator,
                root,
                residual_tolerance=residual_tolerance,
                finite_difference_step=finite_difference_step,
            )
            if root_certificate.certified:
                enclosed = _krawczyk_subset(
                    residual_evaluator,
                    jacobian_interval_evaluator,
                    root,
                    cell.lower_bounds,
                    cell.upper_bounds,
                    finite_difference_step,
                )
        if enclosed and root_certificate is not None:
            candidate_index = next(
                (
                    index
                    for index, candidate in enumerate(candidates)
                    if same_numerical_root(candidate.variable_vector, root)
                ),
                None,
            )
            if candidate_index is None:
                candidate_index = len(candidates)
                candidates.append(
                    Chapter5WLCBoundedBranchCandidate(
                        variable_vector=root.copy(),
                        root_certificate=root_certificate,
                        interval_enclosed=False,
                    )
                )
            completed.append(
                Chapter5WLCBoundedSearchCell(
                    cell.lower_bounds,
                    cell.upper_bounds,
                    cell.depth,
                    "numerical_krawczyk_candidate",
                    candidate_index,
                )
            )
            continue

        if cell.depth >= maximum_subdivision_depth:
            unresolved = Chapter5WLCBoundedSearchCell(
                cell.lower_bounds,
                cell.upper_bounds,
                cell.depth,
                "maximum_subdivision_depth_reached",
                None,
            )
            completed.append(unresolved)
            unresolved_cells.append(unresolved)
            continue
        widths = cell.upper_bounds - cell.lower_bounds
        split_axis = int(np.argmax(widths))
        midpoint = 0.5 * (
            cell.lower_bounds[split_axis] + cell.upper_bounds[split_axis]
        )
        left_upper = cell.upper_bounds.copy()
        left_upper[split_axis] = midpoint
        right_lower = cell.lower_bounds.copy()
        right_lower[split_axis] = midpoint
        queue.extend(
            [
                Chapter5WLCBoundedSearchCell(
                    cell.lower_bounds.copy(),
                    left_upper,
                    cell.depth + 1,
                    "pending",
                    None,
                ),
                Chapter5WLCBoundedSearchCell(
                    right_lower,
                    cell.upper_bounds.copy(),
                    cell.depth + 1,
                    "pending",
                    None,
                ),
            ]
        )

    coverage = False
    status = "floating_interval_diagnostic_not_rigorous"
    return Chapter5WLCBoundedBranchEnumeration(
        lower_bounds=lower.copy(),
        upper_bounds=upper.copy(),
        candidates=tuple(candidates),
        cells=tuple(completed),
        unresolved_cells=tuple(unresolved_cells),
        coverage_complete=bool(coverage),
        extra_branches_found=False,
        status=status,
    )


def certify_chapter5_wlc_convex_hull(
    enumeration: Chapter5WLCBoundedBranchEnumeration,
    potential_evaluator: Callable[[np.ndarray], float],
    *,
    potential_tolerance: float = 1e-9,
) -> Chapter5WLCConvexHullCertificate:
    """Compare root-center potentials without issuing an interval certificate.

    Root-box coverage does not enclose the thermodynamic potential throughout
    those boxes and is not by itself a common-control convex-hull construction.
    The numerical ordering is retained as a diagnostic, but the global verdict
    therefore remains fail closed.
    """

    potentials = tuple(
        float(potential_evaluator(candidate.variable_vector))
        for candidate in enumeration.candidates
    )
    if any(not np.isfinite(value) for value in potentials):
        raise ValueError("candidate potentials must be finite")
    if potentials:
        minimum = min(potentials)
        stable = tuple(
            index
            for index, value in enumerate(potentials)
            if value - minimum <= potential_tolerance
        )
    else:
        stable = ()
    all_enclosed = all(
        candidate.interval_enclosed for candidate in enumeration.candidates
    )
    unique = False
    if not enumeration.coverage_complete:
        status = "convex_hull_coverage_incomplete"
    elif not potentials:
        status = "convex_hull_has_no_candidates"
    elif not all_enclosed:
        status = "convex_hull_candidate_not_interval_enclosed"
    elif len(stable) > 1:
        status = "convex_hull_degenerate_minima"
    else:
        status = "convex_hull_potential_not_interval_enclosed"
    return Chapter5WLCConvexHullCertificate(
        candidate_potentials=potentials,
        stable_candidate_indices=stable,
        coverage_complete=enumeration.coverage_complete,
        certified_unique_global_minimum=unique,
        status=status,
    )


def _scaled_central_jacobian(
    residual_evaluator: Callable[[np.ndarray], np.ndarray],
    variable_vector: np.ndarray,
    relative_step: float,
) -> np.ndarray:
    vector = np.asarray(variable_vector, dtype=float)
    base = np.asarray(residual_evaluator(vector), dtype=float)
    if base.ndim != 1 or base.size != vector.size:
        raise ValueError("the certificate requires a square residual")
    jacobian = np.empty((base.size, vector.size), dtype=float)
    for index in range(vector.size):
        step = relative_step * max(1.0, abs(vector[index]))
        plus = vector.copy()
        minus = vector.copy()
        plus[index] += step
        minus[index] -= step
        plus_residual = np.asarray(residual_evaluator(plus), dtype=float)
        minus_residual = np.asarray(residual_evaluator(minus), dtype=float)
        jacobian[:, index] = (plus_residual - minus_residual) / (2.0 * step)
    if np.any(~np.isfinite(jacobian)):
        raise ValueError("the coexistence Jacobian is not finite")
    return jacobian


def _certify_square_root(
    residual_evaluator: Callable[[np.ndarray], np.ndarray],
    variable_vector: np.ndarray,
    *,
    residual_tolerance: float = 1e-7,
    minimum_singular_value_tolerance: float = 1e-7,
    condition_number_limit: float = 1e8,
    finite_difference_step: float = 1e-5,
    jacobian_step_tolerance: float = 5e-3,
) -> Chapter5WLCNumericalRootCertificate:
    """Fail closed at a repeated root, fold, or unresolved Jacobian step."""

    vector = np.asarray(variable_vector, dtype=float)
    if vector.ndim != 1 or vector.size == 0 or np.any(~np.isfinite(vector)):
        raise ValueError("variable_vector must be a finite nonempty vector")
    if not 0.0 < finite_difference_step < 1e-2:
        raise ValueError("finite_difference_step must lie between zero and 1e-2")
    residual = np.asarray(residual_evaluator(vector), dtype=float)
    if residual.shape != vector.shape or np.any(~np.isfinite(residual)):
        raise ValueError("the certificate requires a finite square residual")
    coarse = _scaled_central_jacobian(
        residual_evaluator,
        vector,
        finite_difference_step,
    )
    fine = _scaled_central_jacobian(
        residual_evaluator,
        vector,
        0.5 * finite_difference_step,
    )
    denominator = max(float(np.linalg.norm(fine)), np.finfo(float).tiny)
    step_error = float(np.linalg.norm(fine - coarse) / denominator)
    singular_values = np.linalg.svd(fine, compute_uv=False)
    minimum = float(np.min(singular_values))
    maximum = float(np.max(singular_values))
    condition = float(maximum / minimum if minimum > 0.0 else np.inf)
    max_abs_residual = float(np.max(np.abs(residual)))
    residual_closed = bool(max_abs_residual < residual_tolerance)
    nonsingular = bool(
        minimum > minimum_singular_value_tolerance
        and condition < condition_number_limit
    )
    step_converged = bool(step_error < jacobian_step_tolerance)
    certified = bool(residual_closed and nonsingular and step_converged)
    if not residual_closed:
        status = "residual_not_closed"
    elif not nonsingular:
        status = "singular_jacobian"
    elif not step_converged:
        status = "jacobian_step_not_converged"
    else:
        status = "local_root_nondegenerate"
    return Chapter5WLCNumericalRootCertificate(
        variable_vector=vector.copy(),
        residual_vector=residual.copy(),
        jacobian=fine,
        singular_values=singular_values,
        max_abs_residual=max_abs_residual,
        minimum_singular_value=minimum,
        condition_number=condition,
        jacobian_step_error=step_error,
        residual_closed=residual_closed,
        jacobian_nonsingular=nonsingular,
        jacobian_step_converged=step_converged,
        certified=certified,
        status=status,
    )


def _coexistence_variable_vector(
    root: Chapter5WLCInfiniteCoexistenceRoot,
) -> np.ndarray:
    result = root.result
    phase = result.nematic.result
    return np.concatenate(
        [
            [
                result.isotropic_molecular_density,
                result.nematic_molecular_density,
            ],
            phase.state.field_coefficients,
            [phase.lambda_effective],
        ]
    )


def _evaluate_full_vector(
    basis: Chapter5WLCBasis,
    variable_vector: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    maier_saupe_strength: float,
) -> Chapter5WLCFullCoexistenceResidual:
    vector = np.asarray(variable_vector, dtype=float)
    field_count = len(basis.degrees) - 1
    if vector.shape != (field_count + 3,) or np.any(~np.isfinite(vector)):
        raise ValueError("full coexistence vector has the wrong shape")
    isotropic_density = float(vector[0])
    nematic_density = float(vector[1])
    field = vector[2 : 2 + field_count]
    lambda_effective = float(vector[-1])
    isotropic = evaluate_chapter5_wlc_infinite_isotropic_state(
        basis=basis,
        molecular_density=isotropic_density,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
    )
    nematic = evaluate_chapter5_wlc_infinite_phase_residual(
        basis=basis,
        molecular_density=nematic_density,
        field_coefficients=field,
        lambda_effective=lambda_effective,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
        maier_saupe_strength=maier_saupe_strength,
    )
    multiplier = float(isotropic.physical_lambda - nematic.physical_lambda)
    pressure = float(
        isotropic.osmotic_pressure - nematic.state.osmotic_pressure
    )
    residual = np.concatenate(
        [
            nematic.field_residuals,
            [nematic.relative_mass_residual, multiplier, pressure],
        ]
    )
    tails = bool(
        isotropic.tail_exponent < 0.0
        and nematic.state.spectral_population.tail_exponent < 0.0
    )
    return Chapter5WLCFullCoexistenceResidual(
        variable_vector=vector.copy(),
        isotropic=isotropic,
        nematic=nematic,
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        residual_vector=residual,
        max_abs_residual=float(np.max(np.abs(residual))),
        tails_normalizable=tails,
    )


def evaluate_chapter5_wlc_full_coexistence(
    basis: Chapter5WLCBasis,
    coexistence_root: Chapter5WLCInfiniteCoexistenceRoot,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCFullCoexistenceResidual:
    """Evaluate the full square residual at an existing coexistence root."""

    return _evaluate_full_vector(
        basis,
        _coexistence_variable_vector(coexistence_root),
        beta,
        stacking_energy,
        excluded_volume_scale,
        persistence_length,
        maier_saupe_strength,
    )


def evaluate_chapter5_wlc_full_coexistence_vector(
    basis: Chapter5WLCBasis,
    variable_vector: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCFullCoexistenceResidual:
    """Evaluate the full square residual at an arbitrary trial vector."""

    return _evaluate_full_vector(
        basis,
        variable_vector,
        beta,
        stacking_energy,
        excluded_volume_scale,
        persistence_length,
        maier_saupe_strength,
    )


def certify_chapter5_wlc_local_branch(
    basis: Chapter5WLCBasis,
    coexistence_root: Chapter5WLCInfiniteCoexistenceRoot,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    *,
    angular_error: float,
    angular_tolerance: float,
    maier_saupe_strength: float = 0.0,
    residual_tolerance: float = 1e-7,
    minimum_singular_value_tolerance: float = 1e-7,
    condition_number_limit: float = 1e8,
    finite_difference_step: float = 1e-5,
    jacobian_step_tolerance: float = 5e-3,
) -> Chapter5WLCLocalBranchCertificate:
    """Certify the conditional IFT hypotheses at one numerical binodal."""

    if not np.isfinite(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    if not np.isfinite(angular_error) or angular_error < 0.0:
        raise ValueError("angular_error must be finite and nonnegative")
    if not np.isfinite(angular_tolerance) or angular_tolerance <= 0.0:
        raise ValueError("angular_tolerance must be finite and positive")
    vector = _coexistence_variable_vector(coexistence_root)

    def residual_at(candidate: np.ndarray, persistence: float) -> np.ndarray:
        return _evaluate_full_vector(
            basis,
            candidate,
            beta,
            stacking_energy,
            excluded_volume_scale,
            persistence,
            maier_saupe_strength,
        ).residual_vector

    numerical = _certify_square_root(
        lambda candidate: residual_at(candidate, persistence_length),
        vector,
        residual_tolerance=residual_tolerance,
        minimum_singular_value_tolerance=minimum_singular_value_tolerance,
        condition_number_limit=condition_number_limit,
        finite_difference_step=finite_difference_step,
        jacobian_step_tolerance=jacobian_step_tolerance,
    )
    parameter_step = finite_difference_step
    plus = residual_at(vector, persistence_length * np.exp(parameter_step))
    minus = residual_at(vector, persistence_length * np.exp(-parameter_step))
    parameter_derivative = (plus - minus) / (2.0 * parameter_step)
    tangent = np.linalg.lstsq(
        numerical.jacobian,
        -parameter_derivative,
        rcond=None,
    )[0]
    point = evaluate_chapter5_wlc_full_coexistence(
        basis,
        coexistence_root,
        beta,
        stacking_energy,
        excluded_volume_scale,
        persistence_length,
        maier_saupe_strength,
    )
    isotropic_gap = float(-point.isotropic.tail_exponent)
    nematic_gap = float(
        -point.nematic.state.spectral_population.tail_exponent
    )
    angular_converged = bool(angular_error < angular_tolerance)
    tails = bool(point.tails_normalizable)
    certified = bool(numerical.certified and angular_converged and tails)
    if not numerical.certified:
        status = numerical.status
    elif not tails:
        status = "tail_not_normalizable"
    elif not angular_converged:
        status = "angular_error_not_converged"
    else:
        status = "local_binodal_branch_certified"
    return Chapter5WLCLocalBranchCertificate(
        persistence_length=float(persistence_length),
        variable_vector=vector.copy(),
        residual_vector=numerical.residual_vector,
        jacobian=numerical.jacobian,
        singular_values=numerical.singular_values,
        max_abs_residual=numerical.max_abs_residual,
        minimum_singular_value=numerical.minimum_singular_value,
        condition_number=numerical.condition_number,
        jacobian_step_error=numerical.jacobian_step_error,
        log_persistence_tangent=tangent,
        isotropic_tail_gap=isotropic_gap,
        nematic_tail_gap=nematic_gap,
        angular_error=float(angular_error),
        angular_tolerance=float(angular_tolerance),
        residual_closed=numerical.residual_closed,
        jacobian_nonsingular=numerical.jacobian_nonsingular,
        jacobian_step_converged=numerical.jacobian_step_converged,
        angular_error_converged=angular_converged,
        tails_normalizable=tails,
        certified=certified,
        status=status,
    )


def certify_chapter5_wlc_rigid_branch_atlas(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    *,
    quadrature_points: int = 192,
    neighborhood_overlap_fraction: float = 0.1,
    residual_tolerance: float = 3e-5,
    jacobian_step_tolerance: float = 5e-2,
) -> Chapter5WLCBranchAtlas:
    """Build an overlapping local-nondegeneracy atlas for the rigid schedule."""

    if not refinement.modal_cutoff_converged:
        raise ValueError("a modal-converged rigid refinement is required")
    if not 0.0 < neighborhood_overlap_fraction < 1.0:
        raise ValueError("neighborhood_overlap_fraction must lie in (0,1)")
    final_points = []
    for persistence_length, degrees in refinement.schedule:
        final_points.append(
            next(
                point
                for point in refinement.points
                if point.persistence_length == persistence_length
                and point.maximum_degree == degrees[-1]
            )
        )
    certificates = []
    for index, point in enumerate(final_points):
        basis = even_legendre_wlc_basis(
            point.maximum_degree,
            max(quadrature_points, 2 * point.maximum_degree + 1),
        )
        certificates.append(
            certify_chapter5_wlc_local_branch(
                basis=basis,
                coexistence_root=point.root,
                beta=refinement.beta,
                stacking_energy=refinement.stacking_energy,
                excluded_volume_scale=refinement.excluded_volume_scale,
                persistence_length=point.persistence_length,
                angular_error=float(refinement.modal_errors[index]),
                angular_tolerance=refinement.modal_tolerance,
                residual_tolerance=residual_tolerance,
                jacobian_step_tolerance=jacobian_step_tolerance,
            )
        )
    centers = np.log(
        np.array([point.persistence_length for point in final_points], dtype=float)
    )
    gaps = np.diff(centers)
    expansion = 0.5 * (1.0 + neighborhood_overlap_fraction)
    half_widths = []
    for index in range(len(centers)):
        adjacent = []
        if index:
            adjacent.append(gaps[index - 1])
        if index < len(gaps):
            adjacent.append(gaps[index])
        half_widths.append(float(expansion * max(adjacent)))
    return assemble_chapter5_wlc_branch_atlas(
        certificates=tuple(certificates),
        log_neighborhood_half_widths=tuple(half_widths),
        minimum_persistence_length=final_points[0].persistence_length,
        maximum_persistence_length=final_points[-1].persistence_length,
    )

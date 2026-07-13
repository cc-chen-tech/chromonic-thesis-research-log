"""High-persistence continuation of the exact-infinite Chapter 5 WLC binodal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteCoexistenceRoot,
    solve_chapter5_wlc_infinite_coexistence,
)


@dataclass(frozen=True)
class Chapter5WLCInfiniteRigidPoint:
    """One exact-length persistence/modal endpoint."""

    persistence_length: float
    maximum_degree: int
    root: Chapter5WLCInfiniteCoexistenceRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    nematic_mean_length: float
    tail_gap: float
    order_parameter_defect: float


@dataclass(frozen=True)
class Chapter5WLCInfiniteRigidRefinement:
    """Ordered persistence continuation with paired modal-cutoff verdicts."""

    schedule: tuple[tuple[float, tuple[int, int]], ...]
    points: tuple[Chapter5WLCInfiniteRigidPoint, ...]
    modal_errors: np.ndarray
    modal_tolerance: float
    finite_roots_converged: bool
    tails_normalizable: bool
    physical_crossings: bool
    modal_cutoff_converged: bool
    status: str


def _relative_change(left: float, right: float) -> float:
    return abs(right - left) / max(1.0, abs(left), abs(right))


def _validate_rigid_schedule(
    schedule: tuple[tuple[float, tuple[int, int]], ...],
) -> tuple[tuple[float, tuple[int, int]], ...]:
    if not schedule:
        raise ValueError("schedule must be nonempty")
    normalized: list[tuple[float, tuple[int, int]]] = []
    previous_persistence = 0.0
    previous_degree = 0
    for persistence_length, degrees in schedule:
        persistence = float(persistence_length)
        if not np.isfinite(persistence) or persistence <= previous_persistence:
            raise ValueError("schedule persistence lengths must strictly increase")
        if len(degrees) != 2:
            raise ValueError("each schedule entry must contain one modal pair")
        left, right = degrees
        if any(
            isinstance(degree, (bool, np.bool_))
            or not isinstance(degree, (int, np.integer))
            or degree < 2
            or degree % 2
            for degree in (left, right)
        ):
            raise ValueError("modal degrees must be positive even integers")
        if not left < right:
            raise ValueError("each modal pair must be strictly increasing")
        if left < previous_degree:
            raise ValueError("modal degrees must be nondecreasing across schedule")
        normalized.append((persistence, (int(left), int(right))))
        previous_persistence = persistence
        previous_degree = int(right)
    return tuple(normalized)


def continue_chapter5_wlc_infinite_rigid_refinement(
    schedule: tuple[tuple[float, tuple[int, int]], ...],
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    quadrature_points: int = 192,
    modal_tolerance: float = 5e-4,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 2e-5,
    phase_max_iterations: int = 120,
    coexistence_max_iterations: int = 120,
    finite_difference_step: float = 1e-5,
    density_step: float = 0.05,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCInfiniteRigidRefinement:
    """Re-solve paired angular cutoffs along an exact-length rigid branch."""

    normalized_schedule = _validate_rigid_schedule(schedule)
    if not np.isfinite(maier_saupe_strength) or maier_saupe_strength != 0.0:
        raise ValueError("maier_saupe_strength must equal zero for this baseline")
    if quadrature_points < 2:
        raise ValueError("quadrature_points must be at least two")
    if not np.isfinite(modal_tolerance) or modal_tolerance <= 0.0:
        raise ValueError("modal_tolerance must be finite and positive")

    isotropic_seed = float(initial_isotropic_molecular_density)
    nematic_seed = float(initial_nematic_molecular_density)
    field_seed = np.asarray(initial_field_coefficients, dtype=float).copy()
    lambda_seed = float(initial_lambda_effective)
    points: list[Chapter5WLCInfiniteRigidPoint] = []
    modal_errors: list[float] = []
    interrupted = False
    for persistence_length, degrees in normalized_schedule:
        pair_points: list[Chapter5WLCInfiniteRigidPoint] = []
        for maximum_degree in degrees:
            basis = even_legendre_wlc_basis(
                maximum_degree=maximum_degree,
                quadrature_points=max(quadrature_points, 2 * maximum_degree + 1),
            )
            prolonged = np.zeros(len(basis.degrees) - 1, dtype=float)
            count = min(len(prolonged), len(field_seed))
            prolonged[:count] = field_seed[:count]
            root = solve_chapter5_wlc_infinite_coexistence(
                basis=basis,
                initial_isotropic_molecular_density=isotropic_seed,
                initial_nematic_molecular_density=nematic_seed,
                initial_field_coefficients=prolonged,
                initial_lambda_effective=lambda_seed,
                beta=beta,
                stacking_energy=stacking_energy,
                excluded_volume_scale=excluded_volume_scale,
                persistence_length=persistence_length,
                phase_tolerance=phase_tolerance,
                coexistence_tolerance=coexistence_tolerance,
                phase_max_iterations=phase_max_iterations,
                coexistence_max_iterations=coexistence_max_iterations,
                finite_difference_step=finite_difference_step,
                density_step=density_step,
                maier_saupe_strength=0.0,
            )
            result = root.result
            nematic = result.nematic.result
            state = nematic.state
            point = Chapter5WLCInfiniteRigidPoint(
                persistence_length=persistence_length,
                maximum_degree=maximum_degree,
                root=root,
                isotropic_molecular_density=result.isotropic_molecular_density,
                nematic_molecular_density=result.nematic_molecular_density,
                nematic_mean_length=state.mean_length,
                tail_gap=-state.spectral_population.tail_exponent,
                order_parameter_defect=1.0 - state.total_order_parameter,
            )
            points.append(point)
            pair_points.append(point)
            isotropic_seed = result.isotropic_molecular_density
            nematic_seed = result.nematic_molecular_density
            field_seed = state.field_coefficients.copy()
            lambda_seed = nematic.lambda_effective
            if not root.converged:
                interrupted = True
                break
        if interrupted:
            break
        left, right = pair_points
        changes = (
            _relative_change(
                left.isotropic_molecular_density,
                right.isotropic_molecular_density,
            ),
            _relative_change(
                left.nematic_molecular_density,
                right.nematic_molecular_density,
            ),
            _relative_change(left.nematic_mean_length, right.nematic_mean_length),
            _relative_change(left.tail_gap, right.tail_gap),
            _relative_change(
                left.order_parameter_defect,
                right.order_parameter_defect,
            ),
        )
        modal_errors.append(max(changes))

    finite_roots = bool(points) and all(point.root.converged for point in points)
    tails = bool(points) and all(
        point.root.result.tails_normalizable for point in points
    )
    crossings = bool(points) and all(
        point.root.transition_direction == "isotropic_to_nematic"
        for point in points
    )
    modal_errors_array = np.asarray(modal_errors, dtype=float)
    modal_converged = bool(
        len(modal_errors) == len(normalized_schedule)
        and np.all(modal_errors_array < modal_tolerance)
    )
    if not finite_roots:
        status = "wlc_infinite_rigid_root_not_converged"
    elif not tails:
        status = "wlc_infinite_rigid_tail_non_normalizable"
    elif not crossings:
        status = "wlc_infinite_rigid_physical_crossing_not_found"
    elif not modal_converged:
        status = "wlc_infinite_rigid_modal_cutoff_not_converged"
    else:
        status = "wlc_infinite_rigid_refinement_converged"
    return Chapter5WLCInfiniteRigidRefinement(
        schedule=normalized_schedule,
        points=tuple(points),
        modal_errors=modal_errors_array,
        modal_tolerance=float(modal_tolerance),
        finite_roots_converged=finite_roots,
        tails_normalizable=tails,
        physical_crossings=crossings,
        modal_cutoff_converged=modal_converged,
        status=status,
    )

"""High-persistence continuation of the exact-infinite Chapter 5 WLC binodal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteCoexistenceRoot,
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)


CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE = (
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
    beta: float
    stacking_energy: float
    excluded_volume_scale: float
    finite_roots_converged: bool
    tails_normalizable: bool
    physical_crossings: bool
    modal_cutoff_converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCInfiniteRigidScaledEndpoint:
    """One final-modal endpoint scaled by the derived rigid powers."""

    persistence_length: float
    maximum_degree: int
    density_scaled: float
    mean_length_scaled: float
    tail_gap_scaled: float
    order_defect_scaled: float
    gap_mean_product: float
    predicted_density_amplitude: float
    predicted_mean_length_amplitude: float
    predicted_tail_gap_amplitude: float
    predicted_order_defect_amplitude: float


@dataclass(frozen=True)
class Chapter5WLCInfiniteRigidEffectivePowers:
    """Logarithmic powers and bounded asymptotic verdict for one window."""

    left_persistence_length: float
    right_persistence_length: float
    density_power: float
    mean_length_power: float
    tail_gap_power: float
    order_defect_power: float
    density_power_error: float
    mean_length_power_error: float
    tail_gap_power_error: float
    order_defect_power_error: float
    left_scaled: Chapter5WLCInfiniteRigidScaledEndpoint
    right_scaled: Chapter5WLCInfiniteRigidScaledEndpoint
    exponent_bounds_satisfied: bool
    prefactors_converged: bool
    status: str


def _relative_change(left: float, right: float) -> float:
    return abs(right - left) / max(1e-12, abs(left), abs(right))


def _prefactor_errors(
    endpoint: Chapter5WLCInfiniteRigidScaledEndpoint,
) -> np.ndarray:
    observed = np.array(
        [
            endpoint.density_scaled,
            endpoint.mean_length_scaled,
            endpoint.tail_gap_scaled,
            endpoint.order_defect_scaled,
        ],
        dtype=float,
    )
    predicted = np.array(
        [
            endpoint.predicted_density_amplitude,
            endpoint.predicted_mean_length_amplitude,
            endpoint.predicted_tail_gap_amplitude,
            endpoint.predicted_order_defect_amplitude,
        ],
        dtype=float,
    )
    return np.abs(observed / predicted - 1.0)


def _prefactors_converged(
    left: Chapter5WLCInfiniteRigidScaledEndpoint,
    right: Chapter5WLCInfiniteRigidScaledEndpoint,
) -> bool:
    left_errors = _prefactor_errors(left)
    right_errors = _prefactor_errors(right)
    return bool(
        np.all(right_errors < 0.1)
        and np.all(right_errors < left_errors)
    )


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
        beta=float(beta),
        stacking_energy=float(stacking_energy),
        excluded_volume_scale=float(excluded_volume_scale),
        finite_roots_converged=finite_roots,
        tails_normalizable=tails,
        physical_crossings=crossings,
        modal_cutoff_converged=modal_converged,
        status=status,
    )


def _final_modal_point(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    persistence_length: float,
) -> Chapter5WLCInfiniteRigidPoint:
    selected = [
        point
        for point in refinement.points
        if point.persistence_length == persistence_length
    ]
    if not selected:
        raise ValueError("requested persistence length is absent from refinement")
    return max(selected, key=lambda point: point.maximum_degree)


def _scaled_endpoint(
    point: Chapter5WLCInfiniteRigidPoint,
    refinement: Chapter5WLCInfiniteRigidRefinement,
) -> Chapter5WLCInfiniteRigidScaledEndpoint:
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=refinement.beta,
        stacking_energy=refinement.stacking_energy,
        excluded_volume_scale=refinement.excluded_volume_scale,
    )
    persistence = point.persistence_length
    return Chapter5WLCInfiniteRigidScaledEndpoint(
        persistence_length=persistence,
        maximum_degree=point.maximum_degree,
        density_scaled=float(
            point.nematic_molecular_density / persistence ** (1.0 / 5.0)
        ),
        mean_length_scaled=float(
            point.nematic_mean_length / np.sqrt(persistence)
        ),
        tail_gap_scaled=float(point.tail_gap * np.sqrt(persistence)),
        order_defect_scaled=float(
            point.order_parameter_defect * persistence ** (4.0 / 5.0)
        ),
        gap_mean_product=float(point.tail_gap * point.nematic_mean_length),
        predicted_density_amplitude=asymptote.nematic_density_amplitude,
        predicted_mean_length_amplitude=asymptote.mean_length_amplitude,
        predicted_tail_gap_amplitude=asymptote.tail_gap_amplitude,
        predicted_order_defect_amplitude=asymptote.order_defect_amplitude,
    )


def evaluate_chapter5_wlc_infinite_rigid_effective_powers(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    left_persistence_length: float,
    right_persistence_length: float,
) -> Chapter5WLCInfiniteRigidEffectivePowers:
    """Evaluate exact logarithmic powers between two final-modal endpoints."""

    if not refinement.finite_roots_converged:
        raise ValueError("a converged infinite rigid refinement is required")
    if not refinement.tails_normalizable:
        raise ValueError("normalizable infinite rigid tails are required")
    if not refinement.physical_crossings:
        raise ValueError("physical crossings are required")
    if not refinement.modal_cutoff_converged:
        raise ValueError("a converged modal cutoff is required")
    left_persistence = float(left_persistence_length)
    right_persistence = float(right_persistence_length)
    if not 0.0 < left_persistence < right_persistence:
        raise ValueError("power window persistence lengths must be increasing")
    left = _final_modal_point(refinement, left_persistence)
    right = _final_modal_point(refinement, right_persistence)

    def power(left_value: float, right_value: float) -> float:
        if left_value <= 0.0 or right_value <= 0.0:
            raise ValueError("effective-power observables must be positive")
        return float(
            np.log(right_value / left_value)
            / np.log(right_persistence / left_persistence)
        )

    density_power = power(
        left.nematic_molecular_density,
        right.nematic_molecular_density,
    )
    mean_power = power(left.nematic_mean_length, right.nematic_mean_length)
    gap_power = power(left.tail_gap, right.tail_gap)
    defect_power = power(
        left.order_parameter_defect,
        right.order_parameter_defect,
    )
    errors = (
        abs(density_power - 0.2),
        abs(mean_power - 0.5),
        abs(gap_power + 0.5),
        abs(defect_power + 0.8),
    )
    left_scaled = _scaled_endpoint(left, refinement)
    right_scaled = _scaled_endpoint(right, refinement)
    exponent_bounds = bool(
        errors[0] < 0.06
        and errors[1] < 0.06
        and errors[2] < 0.03
        and errors[3] < 0.15
    )
    prefactors_converged = _prefactors_converged(left_scaled, right_scaled)
    if exponent_bounds and prefactors_converged:
        status = "wlc_infinite_rigid_exponents_and_prefactors_converged"
    elif exponent_bounds:
        status = (
            "wlc_infinite_rigid_exponents_converged_prefactors_preasymptotic"
        )
    else:
        status = "wlc_infinite_rigid_effective_powers_preasymptotic"
    return Chapter5WLCInfiniteRigidEffectivePowers(
        left_persistence_length=left_persistence,
        right_persistence_length=right_persistence,
        density_power=density_power,
        mean_length_power=mean_power,
        tail_gap_power=gap_power,
        order_defect_power=defect_power,
        density_power_error=errors[0],
        mean_length_power_error=errors[1],
        tail_gap_power_error=errors[2],
        order_defect_power_error=errors[3],
        left_scaled=left_scaled,
        right_scaled=right_scaled,
        exponent_bounds_satisfied=exponent_bounds,
        prefactors_converged=prefactors_converged,
        status=status,
    )

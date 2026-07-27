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
class Chapter5WLCContinuationAttempt:
    """One requested or internally inserted branch-continuation solve."""

    persistence_length: float
    maximum_degree: int
    internal: bool
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCContinuationTrace:
    """Fail-closed record of adaptive persistence/modal homotopy."""

    initial_persistence_length: float
    initial_maximum_degree: int
    attempts: tuple[Chapter5WLCContinuationAttempt, ...]
    inserted_persistence_lengths: tuple[float, ...]
    inserted_maximum_degrees: tuple[int, ...]
    retry_count: int
    closed: bool


class Chapter5WLCContinuationFailure(RuntimeError):
    """Fail-closed continuation error carrying every attempted solve."""

    def __init__(
        self,
        message: str,
        trace: Chapter5WLCContinuationTrace,
    ) -> None:
        super().__init__(message)
        self.trace = trace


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
    continuation_trace: Chapter5WLCContinuationTrace
    status: str


@dataclass(frozen=True)
class _Chapter5WLCContinuationSeed:
    persistence_length: float
    maximum_degree: int
    isotropic_molecular_density: float
    nematic_molecular_density: float
    field_coefficients: np.ndarray
    lambda_effective: float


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
    initial_persistence_length: float,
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
    maximum_homotopy_subdivisions: int = 8,
    minimum_log_persistence_step: float = 1e-3,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCInfiniteRigidRefinement:
    """Re-solve paired angular cutoffs along an exact-length rigid branch."""

    normalized_schedule = _validate_rigid_schedule(schedule)
    initial_persistence = float(initial_persistence_length)
    if not np.isfinite(initial_persistence) or initial_persistence <= 0.0:
        raise ValueError(
            "initial_persistence_length must be finite and positive"
        )
    for name, value in (
        (
            "initial_isotropic_molecular_density",
            initial_isotropic_molecular_density,
        ),
        (
            "initial_nematic_molecular_density",
            initial_nematic_molecular_density,
        ),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    field_seed = np.asarray(initial_field_coefficients, dtype=float).copy()
    if (
        field_seed.ndim != 1
        or not len(field_seed)
        or np.any(~np.isfinite(field_seed))
    ):
        raise ValueError(
            "initial_field_coefficients must be a nonempty finite vector"
        )
    if not np.isfinite(initial_lambda_effective):
        raise ValueError("initial_lambda_effective must be finite")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0.0:
        raise ValueError(
            "excluded_volume_scale must be finite and nonnegative"
        )
    if not np.isfinite(maier_saupe_strength) or maier_saupe_strength != 0.0:
        raise ValueError("maier_saupe_strength must equal zero for this baseline")
    for name, value in (
        ("quadrature_points", quadrature_points),
        ("phase_max_iterations", phase_max_iterations),
        ("coexistence_max_iterations", coexistence_max_iterations),
        ("maximum_homotopy_subdivisions", maximum_homotopy_subdivisions),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, np.integer),
        ):
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if quadrature_points < 2:
        raise ValueError("quadrature_points must be at least two")
    for name, value in (
        ("modal_tolerance", modal_tolerance),
        ("phase_tolerance", phase_tolerance),
        ("coexistence_tolerance", coexistence_tolerance),
        ("finite_difference_step", finite_difference_step),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(density_step) or not 0.0 < density_step < 0.25:
        raise ValueError("density_step must lie strictly between zero and 0.25")
    if (
        not np.isfinite(minimum_log_persistence_step)
        or minimum_log_persistence_step <= 0.0
    ):
        raise ValueError("minimum_log_persistence_step must be finite and positive")

    seed = _Chapter5WLCContinuationSeed(
        persistence_length=initial_persistence,
        maximum_degree=2 * len(field_seed),
        isotropic_molecular_density=float(initial_isotropic_molecular_density),
        nematic_molecular_density=float(initial_nematic_molecular_density),
        field_coefficients=field_seed,
        lambda_effective=float(initial_lambda_effective),
    )
    points: list[Chapter5WLCInfiniteRigidPoint] = []
    modal_errors: list[float] = []
    attempts: list[Chapter5WLCContinuationAttempt] = []
    inserted_persistence_lengths: list[float] = []
    inserted_maximum_degrees: list[int] = []
    retry_count = 0
    interrupted = False

    def failed_trace() -> Chapter5WLCContinuationTrace:
        return Chapter5WLCContinuationTrace(
            initial_persistence_length=initial_persistence,
            initial_maximum_degree=2 * len(field_seed),
            attempts=tuple(attempts),
            inserted_persistence_lengths=tuple(inserted_persistence_lengths),
            inserted_maximum_degrees=tuple(inserted_maximum_degrees),
            retry_count=int(retry_count),
            closed=False,
        )

    def attempt(
        source: _Chapter5WLCContinuationSeed,
        persistence_length: float,
        maximum_degree: int,
        internal: bool,
    ) -> Chapter5WLCInfiniteCoexistenceRoot | None:
        basis = even_legendre_wlc_basis(
            maximum_degree=maximum_degree,
            quadrature_points=max(quadrature_points, 2 * maximum_degree + 1),
        )
        prolonged = np.zeros(len(basis.degrees) - 1, dtype=float)
        count = min(len(prolonged), len(source.field_coefficients))
        prolonged[:count] = source.field_coefficients[:count]
        try:
            root = solve_chapter5_wlc_infinite_coexistence(
                basis=basis,
                initial_isotropic_molecular_density=(
                    source.isotropic_molecular_density
                ),
                initial_nematic_molecular_density=(
                    source.nematic_molecular_density
                ),
                initial_field_coefficients=prolonged,
                initial_lambda_effective=source.lambda_effective,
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
        except RuntimeError as exc:
            attempts.append(
                Chapter5WLCContinuationAttempt(
                    persistence_length=float(persistence_length),
                    maximum_degree=int(maximum_degree),
                    internal=bool(internal),
                    converged=False,
                    status=str(exc),
                )
            )
            return None
        attempts.append(
            Chapter5WLCContinuationAttempt(
                persistence_length=float(persistence_length),
                maximum_degree=int(maximum_degree),
                internal=bool(internal),
                converged=bool(root.converged),
                status=root.status,
            )
        )
        return root

    def seed_from_root(
        root: Chapter5WLCInfiniteCoexistenceRoot,
        persistence_length: float,
        maximum_degree: int,
    ) -> _Chapter5WLCContinuationSeed:
        result = root.result
        nematic = result.nematic.result
        return _Chapter5WLCContinuationSeed(
            persistence_length=float(persistence_length),
            maximum_degree=int(maximum_degree),
            isotropic_molecular_density=result.isotropic_molecular_density,
            nematic_molecular_density=result.nematic_molecular_density,
            field_coefficients=nematic.state.field_coefficients.copy(),
            lambda_effective=nematic.lambda_effective,
        )

    def solve_target(
        source: _Chapter5WLCContinuationSeed,
        persistence_length: float,
        maximum_degree: int,
        internal: bool,
        depth: int = 0,
    ) -> Chapter5WLCInfiniteCoexistenceRoot:
        nonlocal retry_count
        root = attempt(source, persistence_length, maximum_degree, internal)
        if root is not None and root.converged:
            return root
        if depth >= maximum_homotopy_subdivisions:
            raise Chapter5WLCContinuationFailure(
                "adaptive WLC continuation exhausted homotopy subdivisions",
                failed_trace(),
            )
        degree_gap = int(maximum_degree) - source.maximum_degree
        if degree_gap > 2:
            retry_count += 1
            midpoint_degree = source.maximum_degree + 2
            inserted_maximum_degrees.append(midpoint_degree)
            midpoint_root = solve_target(
                source,
                source.persistence_length,
                midpoint_degree,
                True,
                depth + 1,
            )
            midpoint_seed = seed_from_root(
                midpoint_root,
                source.persistence_length,
                midpoint_degree,
            )
            return solve_target(
                midpoint_seed,
                persistence_length,
                maximum_degree,
                internal,
                depth + 1,
            )
        log_span = abs(
            np.log(float(persistence_length) / source.persistence_length)
        )
        if log_span > minimum_log_persistence_step:
            retry_count += 1
            midpoint = float(
                np.sqrt(source.persistence_length * float(persistence_length))
            )
            inserted_persistence_lengths.append(midpoint)
            midpoint_root = solve_target(
                source,
                midpoint,
                maximum_degree,
                True,
                depth + 1,
            )
            midpoint_seed = seed_from_root(
                midpoint_root,
                midpoint,
                maximum_degree,
            )
            return solve_target(
                midpoint_seed,
                persistence_length,
                maximum_degree,
                internal,
                depth + 1,
            )
        raise Chapter5WLCContinuationFailure(
            "adaptive WLC continuation lost the ordered branch at the minimum step",
            failed_trace(),
        )

    for persistence_length, degrees in normalized_schedule:
        pair_points: list[Chapter5WLCInfiniteRigidPoint] = []
        for maximum_degree in degrees:
            root = solve_target(
                seed,
                persistence_length,
                maximum_degree,
                False,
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
            seed = seed_from_root(root, persistence_length, maximum_degree)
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
    trace = Chapter5WLCContinuationTrace(
        initial_persistence_length=initial_persistence,
        initial_maximum_degree=2 * len(field_seed),
        attempts=tuple(attempts),
        inserted_persistence_lengths=tuple(inserted_persistence_lengths),
        inserted_maximum_degrees=tuple(inserted_maximum_degrees),
        retry_count=int(retry_count),
        closed=bool(finite_roots and len(points) == 2 * len(normalized_schedule)),
    )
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
        continuation_trace=trace,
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

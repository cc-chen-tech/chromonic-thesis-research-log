"""Fixed-density susceptibility reduction for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseRoot,
    evaluate_chapter5_wlc_infinite_phase_residual,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    Chapter6ContinuumOccupationBound,
    Chapter6ContinuumOccupationRadius,
)
from chromonic.chapter6_wlc_source_tail import (
    Chapter6AxisymmetricSourceTailBound,
)


@dataclass(frozen=True)
class Chapter6FixedDensitySusceptibilityBlock:
    """Finite center diagnostic for the fixed-density response block."""

    source: Chapter5WLCInfinitePhaseRoot
    maximum_degree: int
    beta_stacking_energy: float
    angular_excluded_scale: float
    maier_saupe_strength: float
    jacobian_steps: np.ndarray
    root_max_abs_residual: float
    interaction_weights: np.ndarray
    full_jacobians: tuple[np.ndarray, ...]
    reduced_jacobians: tuple[np.ndarray, ...]
    whitened_responses: tuple[np.ndarray, ...]
    mass_slopes: np.ndarray
    symmetry_errors: np.ndarray
    minimum_response_eigenvalues: np.ndarray
    response_norms: np.ndarray
    maximum_symmetry_error: float
    minimum_response_eigenvalue: float
    step_spread_allowance: float
    arithmetic_allowance: float
    response_norm_upper_bound: float
    center_response_contractive: bool
    finite_block_closed: bool
    finite_low_block_certified: bool
    status: str


@dataclass(frozen=True)
class Chapter6SourceContractionBudget:
    """Positive low/high block budget without continuum source promotion."""

    source: Chapter5WLCInfinitePhaseRoot
    low_block: Chapter6FixedDensitySusceptibilityBlock
    source_tail: Chapter6AxisymmetricSourceTailBound
    occupation: Chapter6ContinuumOccupationBound
    occupation_radius: Chapter6ContinuumOccupationRadius
    low_response_bound: float
    high_response_bound: float
    cross_block_bound: float
    center_block_operator_bound: float
    tail_interaction_mass: float
    tail_energy_residual_bound: float
    total_interaction_embedding_squared: float
    total_interaction_embedding: float
    candidate_energy_error_bound: float
    candidate_field_error_bound: float
    candidate_multiplier_error_bound: float
    candidate_total_generator_error_bound: float
    certified_occupation_radius: float
    positive_block_reduction_closed: bool
    center_contraction_budget_closed: bool
    candidate_radius_subordinate: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.positive_block_reduction_closed
            and self.center_contraction_budget_closed
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_source_contraction_budget_closed"
        )


@dataclass(frozen=True)
class Chapter6SourceContractionBallTarget:
    """Exact low-block variation target for one proposed field ball."""

    source: Chapter5WLCInfinitePhaseRoot
    budget: Chapter6SourceContractionBudget
    neighborhood_occupation: Chapter6ContinuumOccupationBound
    working_radius: float
    working_energy_radius: float
    high_response_on_ball: float
    invariance_contraction_ceiling: float
    allowable_uniform_low_response: float
    center_low_response: float
    low_response_variation_budget: float
    occupation_radius: float
    working_radius_above_center_candidate: bool
    working_radius_below_occupation_radius: bool
    target_open: bool
    finite_low_block_certified: bool
    continuum_source_enclosed: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _jacobian_step_schedule(values: object) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise TypeError("jacobian_steps must be a finite real sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("jacobian_steps must be a finite real sequence") from error
    if len(raw) < 2:
        raise ValueError("jacobian_steps must contain at least two values")
    steps = np.asarray(
        [_positive_real(value, "jacobian step") for value in raw],
        dtype=float,
    )
    if np.any(np.diff(steps) >= 0.0):
        raise ValueError("jacobian_steps must be strictly decreasing")
    return steps


def chapter6_fixed_density_schur_complement(
    jacobian: np.ndarray,
) -> np.ndarray:
    """Eliminate the scalar mass multiplier from one square Jacobian."""

    matrix = np.asarray(jacobian, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("jacobian must be a square matrix")
    if matrix.shape[0] < 2 or np.any(~np.isfinite(matrix)):
        raise ValueError("jacobian must be finite with dimension at least two")
    mass_slope = float(matrix[-1, -1])
    tolerance = float(
        64.0 * np.finfo(float).eps * max(1.0, np.linalg.norm(matrix, ord=2))
    )
    if abs(mass_slope) <= tolerance:
        raise ValueError("jacobian mass slope must be nonzero")
    return (
        matrix[:-1, :-1]
        - np.outer(matrix[:-1, -1], matrix[-1, :-1]) / mass_slope
    )


def chapter6_positive_block_operator_bound(
    low_block_bound: float,
    high_block_bound: float,
) -> tuple[float, float]:
    """Return the sharp positive-form cross and two-block norm bounds."""

    low = _nonnegative_real(low_block_bound, "low_block_bound")
    high = _nonnegative_real(high_block_bound, "high_block_bound")
    return float(math.sqrt(low * high)), float(low + high)


def evaluate_chapter6_fixed_density_susceptibility_block(
    root: Chapter5WLCInfinitePhaseRoot,
    beta_stacking_energy: float,
    angular_excluded_scale: float,
    maier_saupe_strength: float,
    jacobian_steps: object = (3e-6, 1e-6, 3e-7),
) -> Chapter6FixedDensitySusceptibilityBlock:
    """Evaluate the finite reduced response at a converged ordered source."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    stacking = _finite_real(beta_stacking_energy, "beta_stacking_energy")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    meanfield = _nonnegative_real(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    steps = _jacobian_step_schedule(jacobian_steps)

    state = root.result.state
    basis = state.basis
    density = _positive_real(
        state.target_molecular_density,
        "target molecular density",
    )
    persistence = _positive_real(
        state.propagator.persistence_length,
        "persistence_length",
    )
    field = np.asarray(state.field_coefficients, dtype=float)
    vector = np.concatenate([field, [root.result.lambda_effective]])
    dimension = len(vector)
    if dimension != len(basis.degrees) or np.any(~np.isfinite(vector)):
        raise ValueError("root vector and basis dimensions must agree")

    def evaluate(candidate: np.ndarray) -> np.ndarray:
        return evaluate_chapter5_wlc_infinite_phase_residual(
            basis=basis,
            molecular_density=density,
            field_coefficients=candidate[:-1],
            lambda_effective=float(candidate[-1]),
            beta=1.0,
            stacking_energy=stacking,
            excluded_volume_scale=excluded,
            persistence_length=persistence,
            maier_saupe_strength=meanfield,
        ).residual_vector

    center_residual = np.asarray(evaluate(vector), dtype=float)
    root_residual = float(np.max(np.abs(center_residual)))
    interaction_weights = np.asarray(
        -2.0 * excluded * density * basis.onsager_eigenvalues[1:],
        dtype=float,
    )
    if len(interaction_weights):
        interaction_weights[0] += meanfield * density / 5.0
    if (
        interaction_weights.shape != (dimension - 1,)
        or np.any(~np.isfinite(interaction_weights))
        or np.any(interaction_weights <= 0.0)
    ):
        raise ValueError("interaction whitening weights must be positive")
    square_roots = np.sqrt(interaction_weights)

    full_jacobians: list[np.ndarray] = []
    reduced_jacobians: list[np.ndarray] = []
    whitened_responses: list[np.ndarray] = []
    mass_slopes: list[float] = []
    symmetry_errors: list[float] = []
    minimum_eigenvalues: list[float] = []
    response_norms: list[float] = []
    identity = np.eye(dimension)
    field_identity = np.eye(dimension - 1)
    for step in steps:
        jacobian = np.column_stack(
            [
                (
                    evaluate(vector + step * identity[column])
                    - evaluate(vector - step * identity[column])
                )
                / (2.0 * step)
                for column in range(dimension)
            ]
        )
        reduced = chapter6_fixed_density_schur_complement(jacobian)
        response = field_identity - reduced
        whitened = (
            response / square_roots[:, None] * square_roots[None, :]
        )
        symmetry_error = float(np.linalg.norm(whitened - whitened.T, ord=2))
        symmetric = 0.5 * (whitened + whitened.T)
        eigenvalues = np.linalg.eigvalsh(symmetric)
        response_norm = float(np.max(np.abs(eigenvalues)))
        full_jacobians.append(_readonly(jacobian))
        reduced_jacobians.append(_readonly(reduced))
        whitened_responses.append(_readonly(whitened))
        mass_slopes.append(float(jacobian[-1, -1]))
        symmetry_errors.append(symmetry_error)
        minimum_eigenvalues.append(float(eigenvalues[0]))
        response_norms.append(response_norm)

    mass_values = np.asarray(mass_slopes)
    symmetry_values = np.asarray(symmetry_errors)
    minimum_values = np.asarray(minimum_eigenvalues)
    norm_values = np.asarray(response_norms)
    spread = float(np.max(norm_values) - np.min(norm_values))
    arithmetic = float(
        4096.0
        * np.finfo(float).eps
        * max(
            1.0,
            root_residual,
            float(np.max(np.abs(mass_values))),
            float(np.max(symmetry_values)),
            float(np.max(np.abs(minimum_values))),
            float(np.max(norm_values)),
        )
    )
    upper = float(np.max(norm_values) + spread + arithmetic)
    maximum_symmetry = float(np.max(symmetry_values))
    minimum_response = float(np.min(minimum_values))
    center_contractive = bool(upper < 1.0)
    finite_closed = bool(
        root_residual < 1e-8
        and np.all(mass_values < 0.0)
        and maximum_symmetry < 1e-6
        and minimum_response > -1e-6
        and spread < 1e-4
        and center_contractive
    )
    return Chapter6FixedDensitySusceptibilityBlock(
        source=root,
        maximum_degree=int(basis.maximum_degree),
        beta_stacking_energy=stacking,
        angular_excluded_scale=excluded,
        maier_saupe_strength=meanfield,
        jacobian_steps=_readonly(steps),
        root_max_abs_residual=root_residual,
        interaction_weights=_readonly(interaction_weights),
        full_jacobians=tuple(full_jacobians),
        reduced_jacobians=tuple(reduced_jacobians),
        whitened_responses=tuple(whitened_responses),
        mass_slopes=_readonly(mass_values),
        symmetry_errors=_readonly(symmetry_values),
        minimum_response_eigenvalues=_readonly(minimum_values),
        response_norms=_readonly(norm_values),
        maximum_symmetry_error=maximum_symmetry,
        minimum_response_eigenvalue=minimum_response,
        step_spread_allowance=spread,
        arithmetic_allowance=arithmetic,
        response_norm_upper_bound=upper,
        center_response_contractive=center_contractive,
        finite_block_closed=finite_closed,
        finite_low_block_certified=False,
        status=(
            "chapter6_fixed_density_susceptibility_block_closed"
            if finite_closed
            else "chapter6_fixed_density_susceptibility_block_not_closed"
        ),
    )


def evaluate_chapter6_source_contraction_budget(
    low_block: Chapter6FixedDensitySusceptibilityBlock,
    source_tail: Chapter6AxisymmetricSourceTailBound,
    occupation: Chapter6ContinuumOccupationBound,
    occupation_radius: Chapter6ContinuumOccupationRadius,
) -> Chapter6SourceContractionBudget:
    """Combine the exact positive-block theorem with finite low data."""

    if not isinstance(low_block, Chapter6FixedDensitySusceptibilityBlock):
        raise TypeError("low_block has the wrong type")
    if not isinstance(source_tail, Chapter6AxisymmetricSourceTailBound):
        raise TypeError("source_tail has the wrong type")
    if not isinstance(occupation, Chapter6ContinuumOccupationBound):
        raise TypeError("occupation has the wrong type")
    if not isinstance(occupation_radius, Chapter6ContinuumOccupationRadius):
        raise TypeError("occupation_radius has the wrong type")
    source = low_block.source
    if occupation.source is not source or occupation_radius.source is not source:
        raise ValueError("all contraction inputs must use the same source root")
    if source_tail.maximum_degree != low_block.maximum_degree:
        raise ValueError("source tail and low block cutoffs must agree")
    if not math.isclose(
        source_tail.molecular_density,
        source.result.state.target_molecular_density,
        rel_tol=1e-12,
        abs_tol=1e-14,
    ):
        raise ValueError("source tail density must match the source root")
    if not math.isclose(
        occupation.field_error_bound,
        0.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("center occupation must use the unshifted reference")
    if not math.isclose(
        occupation_radius.source_tail_linf_bound,
        0.0,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("occupation radius must start at zero reference error")

    low = _nonnegative_real(
        low_block.response_norm_upper_bound,
        "low response bound",
    )
    high = _nonnegative_real(
        occupation.contraction_ratio,
        "high response bound",
    )
    cross, total = chapter6_positive_block_operator_bound(low, high)
    tail_mass = _nonnegative_real(
        source_tail.field_linf_tail_bound,
        "tail interaction mass",
    )
    tail_energy = float(math.sqrt(tail_mass))
    state = source.result.state
    embedding_squared = float(
        2.0
        * low_block.angular_excluded_scale
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + low_block.maier_saupe_strength * state.target_molecular_density
    )
    embedding = float(math.sqrt(embedding_squared))
    if total < 1.0:
        energy_error = float(tail_energy / (1.0 - total))
        field_error = float(embedding * energy_error)
        multiplier_error = field_error
        generator_error = float(field_error + multiplier_error)
    else:
        energy_error = float("inf")
        field_error = float("inf")
        multiplier_error = float("inf")
        generator_error = float("inf")
    certified_radius = _nonnegative_real(
        occupation_radius.radius_lower_bound,
        "certified occupation radius",
    )
    positive_reduction = bool(
        low_block.finite_block_closed
        and source_tail.closed
        and occupation.reference_transfer_enclosed
        and occupation_radius.reference_transfer_enclosed
        and occupation_radius.radius_closed
    )
    center_budget = bool(
        positive_reduction
        and total < 1.0
        and math.isfinite(energy_error)
        and math.isfinite(field_error)
    )
    subordinate = bool(center_budget and generator_error < certified_radius)
    return Chapter6SourceContractionBudget(
        source=source,
        low_block=low_block,
        source_tail=source_tail,
        occupation=occupation,
        occupation_radius=occupation_radius,
        low_response_bound=low,
        high_response_bound=high,
        cross_block_bound=cross,
        center_block_operator_bound=total,
        tail_interaction_mass=tail_mass,
        tail_energy_residual_bound=tail_energy,
        total_interaction_embedding_squared=embedding_squared,
        total_interaction_embedding=embedding,
        candidate_energy_error_bound=energy_error,
        candidate_field_error_bound=field_error,
        candidate_multiplier_error_bound=multiplier_error,
        candidate_total_generator_error_bound=generator_error,
        certified_occupation_radius=certified_radius,
        positive_block_reduction_closed=positive_reduction,
        center_contraction_budget_closed=center_budget,
        candidate_radius_subordinate=subordinate,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_source_contraction_budget_closed"
            if center_budget
            else "chapter6_source_contraction_budget_not_closed"
        ),
    )


def evaluate_chapter6_source_contraction_ball_target(
    budget: Chapter6SourceContractionBudget,
    neighborhood_occupation: Chapter6ContinuumOccupationBound,
    working_radius: float,
) -> Chapter6SourceContractionBallTarget:
    """Convert one proposed ball into an exact low-response target."""

    if not isinstance(budget, Chapter6SourceContractionBudget):
        raise TypeError("budget has the wrong type")
    if not budget.closed:
        raise ValueError("budget must be closed")
    if not isinstance(neighborhood_occupation, Chapter6ContinuumOccupationBound):
        raise TypeError("neighborhood_occupation has the wrong type")
    source = budget.source
    if neighborhood_occupation.source is not source:
        raise ValueError("neighborhood occupation must use the budget source")
    radius = _positive_real(working_radius, "working_radius")
    expected_field_error = float(2.0 * radius)
    if not math.isclose(
        neighborhood_occupation.field_error_bound,
        expected_field_error,
        rel_tol=1e-11,
        abs_tol=1e-13,
    ):
        raise ValueError(
            "neighborhood occupation must include field and multiplier errors"
        )
    high = _nonnegative_real(
        neighborhood_occupation.contraction_ratio,
        "high response on ball",
    )
    energy_radius = float(radius / budget.total_interaction_embedding)
    ceiling = float(
        1.0 - budget.tail_energy_residual_bound / energy_radius
    )
    allowable_low = float(ceiling - high)
    center_low = float(budget.low_response_bound)
    variation = float(allowable_low - center_low)
    occupation_radius = float(budget.certified_occupation_radius)
    above_candidate = bool(radius > budget.candidate_field_error_bound)
    below_occupation = bool(2.0 * radius < occupation_radius)
    target_open = bool(
        neighborhood_occupation.reference_transfer_enclosed
        and above_candidate
        and below_occupation
        and ceiling > 0.0
        and allowable_low > center_low
        and variation > 0.0
    )
    return Chapter6SourceContractionBallTarget(
        source=source,
        budget=budget,
        neighborhood_occupation=neighborhood_occupation,
        working_radius=radius,
        working_energy_radius=energy_radius,
        high_response_on_ball=high,
        invariance_contraction_ceiling=ceiling,
        allowable_uniform_low_response=allowable_low,
        center_low_response=center_low,
        low_response_variation_budget=variation,
        occupation_radius=occupation_radius,
        working_radius_above_center_candidate=above_candidate,
        working_radius_below_occupation_radius=below_occupation,
        target_open=target_open,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        status=(
            "chapter6_source_contraction_ball_target_open"
            if target_open
            else "chapter6_source_contraction_ball_target_not_open"
        ),
    )

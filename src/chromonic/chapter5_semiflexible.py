"""Semiflexible Gaussian closure for the annealed Chapter 5 theory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_annealed import (
    Chapter5AnnealedIsotropicState,
    evaluate_chapter5_annealed_isotropic_state,
)
from chromonic.odf import AngularGrid, axisymmetric_grid, normalize_odf


GAUSSIAN_PAIR_COEFFICIENT = float(np.sqrt(np.pi / 2.0))


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleState:
    """One evaluation of the semiflexible Gaussian free-energy ledger."""

    lengths: np.ndarray
    aggregate_densities: np.ndarray
    alignment_parameters: np.ndarray
    molecular_density: float
    aggregate_density: float
    mean_length: float
    order_parameters: np.ndarray
    ideal_stacking_free_energy_density: float
    orientational_free_energy_density: float
    flexibility_free_energy_density: float
    excluded_free_energy_density: float
    free_energy_density: float
    aggregate_chemical_potentials: np.ndarray
    osmotic_pressure: float
    alignment_residuals: np.ndarray
    terminal_molecular_weight: float
    minimum_significant_alignment: float
    gaussian_validity_status: str


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleResidual:
    """Closed reaction, alignment, and molecular-mass residual."""

    state: Chapter5GaussianSemiflexibleState
    beta_lambda_1: float
    reaction_residuals: np.ndarray
    scaled_alignment_residuals: np.ndarray
    molecular_density_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleRoot:
    """Damped-Newton root of one fixed-density Gaussian nematic phase."""

    result: Chapter5GaussianSemiflexibleResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5GaussianTailDiagnostic:
    """Infinite-length tail and Gaussian-support audit for one phase root."""

    alpha_infinity: float
    tail_exponent: float
    terminal_molecular_weight: float
    normalizable: bool
    tail_status: str
    gaussian_validity_status: str


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleCoexistenceResidual:
    """Multiplier-eliminated I-N coexistence residual at one nematic density."""

    isotropic: Chapter5AnnealedIsotropicState
    nematic: Chapter5GaussianSemiflexibleRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tail: Chapter5GaussianTailDiagnostic


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleCoexistenceRoot:
    """Branch-preserving pressure root after multiplier elimination."""

    result: Chapter5GaussianSemiflexibleCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleCutoffPoint:
    """One finite aggregate-length cutoff on a persistence branch."""

    persistence_length: float
    length_cutoff: int
    root: Chapter5GaussianSemiflexibleCoexistenceRoot
    isotropic_mean_length: float
    nematic_mean_length: float
    terminal_molecular_weight: float


@dataclass(frozen=True)
class Chapter5GaussianSemiflexiblePersistenceScan:
    """Persistence-length and aggregate-cutoff convergence audit."""

    points: tuple[Chapter5GaussianSemiflexibleCutoffPoint, ...]
    persistence_lengths: tuple[float, ...]
    length_cutoffs: tuple[int, ...]
    converged: bool
    status: str


def _validated_semiflexible_inputs(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    alignment_parameters: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    densities = np.asarray(aggregate_densities, dtype=float)
    alignments = np.asarray(alignment_parameters, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if densities.shape != lengths.shape or alignments.shape != lengths.shape:
        raise ValueError("density and alignment arrays must match lengths")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(lengths) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    if np.any(~np.isfinite(alignments)) or np.any(alignments <= 0.0):
        raise ValueError("alignment_parameters must be finite and positive")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if (
        not np.isfinite(excluded_volume_scale)
        or excluded_volume_scale < 0.0
    ):
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if np.isnan(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be positive or infinity")
    return lengths, densities, alignments


def _classify_gaussian_alignment(minimum_alignment: float) -> str:
    if minimum_alignment >= 10.0:
        return "gaussian_strong_order_valid"
    if minimum_alignment >= 3.0:
        return "gaussian_marginal_requires_wlc_check"
    return "gaussian_invalid_requires_wlc_scft"


def classify_chapter5_gaussian_validity(
    aggregate_densities: np.ndarray,
    lengths: np.ndarray,
    alignment_parameters: np.ndarray,
    molecular_weight_threshold: float = 1e-4,
) -> tuple[float, str]:
    """Classify Gaussian validity on the molecularly significant support."""

    densities = np.asarray(aggregate_densities, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    alignments = np.asarray(alignment_parameters, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if densities.shape != lengths.shape or alignments.shape != lengths.shape:
        raise ValueError("density and alignment arrays must match lengths")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    if np.any(~np.isfinite(alignments)) or np.any(alignments <= 0.0):
        raise ValueError("alignment_parameters must be finite and positive")
    if (
        not np.isfinite(molecular_weight_threshold)
        or molecular_weight_threshold <= 0.0
        or molecular_weight_threshold > 1.0
    ):
        raise ValueError("molecular_weight_threshold must lie in (0, 1]")
    molecular_densities = lengths * densities
    weights = molecular_densities / float(np.sum(molecular_densities))
    significant = weights >= molecular_weight_threshold
    if not np.any(significant):
        raise ValueError("no species meets the molecular-weight threshold")
    minimum = float(np.min(alignments[significant]))
    return minimum, _classify_gaussian_alignment(minimum)


def gaussian_odf_on_grid(grid: AngularGrid, alpha: float) -> np.ndarray:
    """Return the normalized strong-order Gaussian ODF on ``mu in [0, 1]``."""

    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")
    theta = np.arccos(grid.nodes)
    exponent = -0.5 * alpha * theta * theta
    exponent -= float(np.max(exponent))
    return normalize_odf(grid, np.exp(exponent))


def evaluate_chapter5_gaussian_semiflexible_free_energy(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    alignment_parameters: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianSemiflexibleState:
    """Evaluate the Wensink-type Gaussian free energy and all derivatives."""

    lengths, densities, alignments = _validated_semiflexible_inputs(
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        alignment_parameters=alignment_parameters,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
    )
    inverse_persistence = (
        0.0 if np.isinf(persistence_length) else 1.0 / persistence_length
    )
    molecular_densities = lengths * densities
    molecular_density = float(np.sum(molecular_densities))
    aggregate_density = float(np.sum(densities))
    pair_averages = GAUSSIAN_PAIR_COEFFICIENT * np.sqrt(
        1.0 / alignments[:, None] + 1.0 / alignments[None, :]
    )

    ideal_stacking = float(
        np.dot(
            densities,
            np.log(densities) - 1.0 + beta * stacking_energy,
        )
    )
    orientational = float(np.dot(densities, np.log(alignments) - 1.0))
    flexibility_per_aggregate = (
        lengths * alignments * inverse_persistence / 4.0
    )
    flexibility = float(np.dot(densities, flexibility_per_aggregate))
    excluded = float(
        excluded_volume_scale
        * np.dot(molecular_densities, pair_averages @ molecular_densities)
    )
    free_energy = ideal_stacking + orientational + flexibility + excluded

    chemical_potentials = (
        np.log(densities)
        + beta * stacking_energy
        + np.log(alignments)
        - 1.0
        + flexibility_per_aggregate
        + 2.0
        * excluded_volume_scale
        * lengths
        * (pair_averages @ molecular_densities)
    )
    ratio_matrix = 1.0 + alignments[:, None] / alignments[None, :]
    alignment_residuals = (
        np.sqrt(alignments)
        + lengths * alignments**1.5 * inverse_persistence / 4.0
        - excluded_volume_scale
        * GAUSSIAN_PAIR_COEFFICIENT
        * lengths
        * (ratio_matrix**-0.5 @ molecular_densities)
    )

    molecular_weights = molecular_densities / molecular_density
    minimum_alignment, validity_status = classify_chapter5_gaussian_validity(
        aggregate_densities=densities,
        lengths=lengths,
        alignment_parameters=alignments,
    )
    return Chapter5GaussianSemiflexibleState(
        lengths=lengths.copy(),
        aggregate_densities=densities.copy(),
        alignment_parameters=alignments.copy(),
        molecular_density=molecular_density,
        aggregate_density=aggregate_density,
        mean_length=molecular_density / aggregate_density,
        order_parameters=1.0 - 3.0 / alignments,
        ideal_stacking_free_energy_density=ideal_stacking,
        orientational_free_energy_density=orientational,
        flexibility_free_energy_density=flexibility,
        excluded_free_energy_density=excluded,
        free_energy_density=free_energy,
        aggregate_chemical_potentials=chemical_potentials,
        osmotic_pressure=aggregate_density + excluded,
        alignment_residuals=alignment_residuals,
        terminal_molecular_weight=float(molecular_weights[-1]),
        minimum_significant_alignment=minimum_alignment,
        gaussian_validity_status=validity_status,
    )


def _positive_values_from_logs(
    log_values: np.ndarray,
    expected_shape: tuple[int, ...],
    name: str,
    maximum_log: float,
) -> np.ndarray:
    values = np.asarray(log_values, dtype=float)
    if values.shape != expected_shape:
        raise ValueError(f"{name} must match lengths")
    if np.any(~np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    minimum_log = float(np.log(np.finfo(float).tiny))
    if np.any(values < minimum_log) or np.any(values > maximum_log):
        raise ValueError(f"{name} lies outside the safe exponential range")
    return np.exp(values)


def evaluate_chapter5_gaussian_semiflexible_residual(
    lengths: np.ndarray,
    molecular_density: float,
    log_aggregate_densities: np.ndarray,
    log_alignment_parameters: np.ndarray,
    beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianSemiflexibleResidual:
    """Evaluate the finite ``2 Lmax + 1`` Gaussian phase equations."""

    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(beta_lambda_1):
        raise ValueError("beta_lambda_1 must be finite")

    density_log_limit = float(
        np.log(np.finfo(float).max)
        - np.log(16.0 * len(lengths) * max(1.0, float(np.max(lengths))))
    )
    alignment_log_limit = float(0.6 * np.log(np.finfo(float).max))
    densities = _positive_values_from_logs(
        log_aggregate_densities,
        lengths.shape,
        "log_aggregate_densities",
        density_log_limit,
    )
    alignments = _positive_values_from_logs(
        log_alignment_parameters,
        lengths.shape,
        "log_alignment_parameters",
        alignment_log_limit,
    )
    state = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths=lengths,
        aggregate_densities=densities,
        alignment_parameters=alignments,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
    )
    reaction = state.aggregate_chemical_potentials + beta_lambda_1 * lengths
    scaled_alignment = state.alignment_residuals / np.sqrt(alignments)
    mass = (state.molecular_density - molecular_density) / molecular_density
    vector = np.concatenate([reaction, scaled_alignment, [mass]])
    if np.any(~np.isfinite(vector)):
        raise ValueError("semiflexible residual is not finite")
    return Chapter5GaussianSemiflexibleResidual(
        state=state,
        beta_lambda_1=float(beta_lambda_1),
        reaction_residuals=reaction,
        scaled_alignment_residuals=scaled_alignment,
        molecular_density_residual=float(mass),
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
    )


def solve_chapter5_gaussian_semiflexible_phase(
    lengths: np.ndarray,
    molecular_density: float,
    initial_log_aggregate_densities: np.ndarray,
    initial_log_alignment_parameters: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
) -> Chapter5GaussianSemiflexibleRoot:
    """Solve reaction, alignment, and molecular-mass stationarity together."""

    lengths = np.asarray(lengths, dtype=float)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    vector = np.concatenate(
        [
            np.asarray(initial_log_aggregate_densities, dtype=float),
            np.asarray(initial_log_alignment_parameters, dtype=float),
            [float(initial_beta_lambda_1)],
        ]
    )
    expected_size = 2 * len(lengths) + 1
    if vector.shape != (expected_size,) or np.any(~np.isfinite(vector)):
        raise ValueError("initial phase vector has the wrong shape or is not finite")

    def evaluate(candidate: np.ndarray) -> Chapter5GaussianSemiflexibleResidual:
        return evaluate_chapter5_gaussian_semiflexible_residual(
            lengths=lengths,
            molecular_density=molecular_density,
            log_aggregate_densities=candidate[: len(lengths)],
            log_alignment_parameters=candidate[len(lengths) : 2 * len(lengths)],
            beta_lambda_1=float(candidate[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
        )

    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(max_iterations):
        if current.max_abs_residual < tolerance:
            break
        base = current.residual_vector
        jacobian = np.empty((base.size, vector.size), dtype=float)
        for index in range(vector.size):
            step = finite_difference_step * max(1.0, abs(vector[index]))
            shifted = vector.copy()
            shifted[index] += step
            try:
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (shifted_residual - base) / step
            except ValueError:
                shifted[index] = vector[index] - step
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (base - shifted_residual) / step
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        if np.any(~np.isfinite(delta)):
            break
        accepted = False
        damping = 1.0
        for _ in range(20):
            candidate_vector = vector + damping * delta
            try:
                candidate = evaluate(candidate_vector)
            except ValueError:
                damping *= 0.5
                continue
            if candidate.max_abs_residual < current.max_abs_residual:
                vector = candidate_vector
                current = candidate
                accepted = True
                break
            damping *= 0.5
        step_history.append(float(damping * np.linalg.norm(delta)))
        residual_history.append(current.max_abs_residual)
        if not accepted:
            break

    residual_closed = current.max_abs_residual < tolerance
    ordered = float(np.max(current.state.order_parameters)) > 1e-3
    if residual_closed and ordered:
        status = "gaussian_phase_converged"
    elif residual_closed:
        status = "gaussian_ordered_branch_lost"
    else:
        status = "gaussian_phase_not_converged"
    return Chapter5GaussianSemiflexibleRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=bool(residual_closed and ordered),
        status=status,
    )


def diagnose_chapter5_gaussian_semiflexible_tail(
    root: Chapter5GaussianSemiflexibleRoot,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianTailDiagnostic:
    """Solve the large-length alignment equation and classify its mass tail."""

    if not root.converged:
        raise ValueError("a converged ordered phase root is required")
    if (
        not np.isfinite(excluded_volume_scale)
        or excluded_volume_scale <= 0.0
    ):
        raise ValueError("excluded_volume_scale must be finite and positive")
    state = root.result.state
    if np.isinf(persistence_length):
        return Chapter5GaussianTailDiagnostic(
            alpha_infinity=float("nan"),
            tail_exponent=float("nan"),
            terminal_molecular_weight=state.terminal_molecular_weight,
            normalizable=False,
            tail_status="gaussian_rigid_tail_undefined",
            gaussian_validity_status=state.gaussian_validity_status,
        )
    if not np.isfinite(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    molecular_densities = state.lengths * state.aggregate_densities

    def asymptotic_residual(log_alpha: float) -> float:
        alpha = float(np.exp(log_alpha))
        left = alpha**1.5 / (4.0 * persistence_length)
        right = (
            excluded_volume_scale
            * GAUSSIAN_PAIR_COEFFICIENT
            * np.dot(
                molecular_densities,
                (1.0 + alpha / state.alignment_parameters) ** -0.5,
            )
        )
        return float(left - right)

    lower = -60.0
    upper = float(max(0.0, np.log(np.max(state.alignment_parameters))))
    while asymptotic_residual(upper) <= 0.0:
        upper += 2.0
        if upper > 400.0:
            raise RuntimeError("could not bracket alpha_infinity")
    for _ in range(180):
        midpoint = 0.5 * (lower + upper)
        value = asymptotic_residual(midpoint)
        if abs(value) < 1e-13:
            lower = midpoint
            upper = midpoint
            break
        if value > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    alpha_infinity = float(np.exp(0.5 * (lower + upper)))
    pair_tail = GAUSSIAN_PAIR_COEFFICIENT * np.sqrt(
        1.0 / alpha_infinity + 1.0 / state.alignment_parameters
    )
    tail_exponent = float(
        -root.result.beta_lambda_1
        - alpha_infinity / (4.0 * persistence_length)
        - 2.0
        * excluded_volume_scale
        * np.dot(molecular_densities, pair_tail)
    )
    normalizable = tail_exponent < 0.0
    return Chapter5GaussianTailDiagnostic(
        alpha_infinity=alpha_infinity,
        tail_exponent=tail_exponent,
        terminal_molecular_weight=state.terminal_molecular_weight,
        normalizable=normalizable,
        tail_status=(
            "gaussian_tail_normalizable"
            if normalizable
            else "gaussian_tail_non_normalizable"
        ),
        gaussian_validity_status=state.gaussian_validity_status,
    )


def _solve_gaussian_isotropic_density_for_beta_lambda(
    grid: AngularGrid,
    length_cutoff: int,
    target_beta_lambda_1: float,
    initial_molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int,
) -> Chapter5AnnealedIsotropicState:
    if not np.isfinite(target_beta_lambda_1):
        raise ValueError("target_beta_lambda_1 must be finite")
    if (
        not np.isfinite(initial_molecular_density)
        or initial_molecular_density <= 0.0
    ):
        raise ValueError("initial_molecular_density must be finite and positive")

    lengths = np.arange(1, length_cutoff + 1, dtype=float)

    def beta_lambda_at(density: float) -> float:
        target_log_mass = float(np.log(density))

        def log_mass(log_ratio: float) -> float:
            terms = (
                np.log(lengths)
                - beta * stacking_energy
                + log_ratio * lengths
            )
            shift = float(np.max(terms))
            return float(shift + np.log(np.sum(np.exp(terms - shift))))

        lower_log_ratio = -1000.0
        upper_log_ratio = 10.0
        for _ in range(200):
            midpoint = 0.5 * (lower_log_ratio + upper_log_ratio)
            if log_mass(midpoint) > target_log_mass:
                upper_log_ratio = midpoint
            else:
                lower_log_ratio = midpoint
        log_ratio = 0.5 * (lower_log_ratio + upper_log_ratio)
        return float(
            -log_ratio
            - 2.0
            * excluded_volume_scale
            * density
            * (np.pi / 4.0)
        )

    lower_density = min(1e-10, 0.01 * initial_molecular_density)
    upper_density = max(1.0, initial_molecular_density)
    lower_residual = beta_lambda_at(lower_density) - target_beta_lambda_1
    upper_residual = beta_lambda_at(upper_density) - target_beta_lambda_1
    while lower_residual < 0.0:
        lower_density *= 0.1
        lower_residual = beta_lambda_at(lower_density) - target_beta_lambda_1
    while upper_residual > 0.0:
        upper_density *= 2.0
        if upper_density > 1e6:
            raise RuntimeError("could not bracket isotropic multiplier equality")
        upper_residual = beta_lambda_at(upper_density) - target_beta_lambda_1
    for _ in range(120):
        midpoint_density = 0.5 * (lower_density + upper_density)
        residual = beta_lambda_at(midpoint_density) - target_beta_lambda_1
        if abs(residual) < 1e-12:
            lower_density = midpoint_density
            upper_density = midpoint_density
            break
        if residual > 0.0:
            lower_density = midpoint_density
        else:
            upper_density = midpoint_density
    return evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=0.5 * (lower_density + upper_density),
        length_cutoff=length_cutoff,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )


def evaluate_chapter5_gaussian_semiflexible_coexistence_point(
    grid: AngularGrid,
    lengths: np.ndarray,
    nematic_molecular_density: float,
    initial_isotropic_molecular_density: float,
    initial_log_nematic_densities: np.ndarray,
    initial_log_alignment_parameters: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
    azimuth_points: int = 192,
) -> Chapter5GaussianSemiflexibleCoexistenceResidual:
    """Solve one ordered phase and eliminate isotropic multiplier equality."""

    lengths = np.asarray(lengths, dtype=float)
    nematic = solve_chapter5_gaussian_semiflexible_phase(
        lengths=lengths,
        molecular_density=nematic_molecular_density,
        initial_log_aggregate_densities=initial_log_nematic_densities,
        initial_log_alignment_parameters=initial_log_alignment_parameters,
        initial_beta_lambda_1=initial_beta_lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
    )
    if not nematic.converged:
        raise RuntimeError("gaussian ordered phase did not converge")
    isotropic = _solve_gaussian_isotropic_density_for_beta_lambda(
        grid=grid,
        length_cutoff=len(lengths),
        target_beta_lambda_1=nematic.result.beta_lambda_1,
        initial_molecular_density=initial_isotropic_molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    multiplier = isotropic.beta_lambda_1 - nematic.result.beta_lambda_1
    pressure = (
        isotropic.functional.osmotic_pressure
        - nematic.result.state.osmotic_pressure
    )
    vector = np.array([multiplier, pressure], dtype=float)
    tail = diagnose_chapter5_gaussian_semiflexible_tail(
        root=nematic,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
    )
    return Chapter5GaussianSemiflexibleCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_molecular_density=isotropic.functional.molecular_density,
        nematic_molecular_density=float(nematic_molecular_density),
        multiplier_residual=float(multiplier),
        pressure_residual=float(pressure),
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        tail=tail,
    )


def solve_chapter5_gaussian_semiflexible_coexistence(
    grid: AngularGrid,
    lengths: np.ndarray,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_log_nematic_densities: np.ndarray,
    initial_log_alignment_parameters: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 50,
    coexistence_max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    azimuth_points: int = 192,
) -> Chapter5GaussianSemiflexibleCoexistenceRoot:
    """Solve finite-cutoff annealed I-N coexistence on the ordered branch."""

    if not np.isfinite(coexistence_tolerance) or coexistence_tolerance <= 0.0:
        raise ValueError("coexistence_tolerance must be finite and positive")
    if coexistence_max_iterations < 1:
        raise ValueError("coexistence_max_iterations must be positive")
    lengths = np.asarray(lengths, dtype=float)

    def evaluate(
        nematic_density: float,
        isotropic_density_seed: float,
        log_density_seed: np.ndarray,
        log_alignment_seed: np.ndarray,
        lambda_seed: float,
    ) -> Chapter5GaussianSemiflexibleCoexistenceResidual:
        return evaluate_chapter5_gaussian_semiflexible_coexistence_point(
            grid=grid,
            lengths=lengths,
            nematic_molecular_density=nematic_density,
            initial_isotropic_molecular_density=isotropic_density_seed,
            initial_log_nematic_densities=log_density_seed,
            initial_log_alignment_parameters=log_alignment_seed,
            initial_beta_lambda_1=lambda_seed,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )

    current = evaluate(
        nematic_density=initial_nematic_molecular_density,
        isotropic_density_seed=initial_isotropic_molecular_density,
        log_density_seed=np.asarray(initial_log_nematic_densities, dtype=float),
        log_alignment_seed=np.asarray(
            initial_log_alignment_parameters,
            dtype=float,
        ),
        lambda_seed=initial_beta_lambda_1,
    )
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    best = current
    bracket: tuple[
        Chapter5GaussianSemiflexibleCoexistenceResidual,
        Chapter5GaussianSemiflexibleCoexistenceResidual,
    ] | None = None
    branch_lost = False

    if current.max_abs_residual >= coexistence_tolerance:
        direction = 0.94 if current.pressure_residual < 0.0 else 1.06
        previous = current
        for _ in range(max(20, coexistence_max_iterations)):
            state = previous.nematic.result.state
            candidate_density = previous.nematic_molecular_density * direction
            try:
                candidate = evaluate(
                    nematic_density=candidate_density,
                    isotropic_density_seed=previous.isotropic_molecular_density,
                    log_density_seed=np.log(state.aggregate_densities),
                    log_alignment_seed=np.log(state.alignment_parameters),
                    lambda_seed=previous.nematic.result.beta_lambda_1,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(abs(np.log(direction)))
            residual_history.append(candidate.max_abs_residual)
            if abs(candidate.pressure_residual) < abs(best.pressure_residual):
                best = candidate
            if previous.pressure_residual * candidate.pressure_residual <= 0.0:
                bracket = (previous, candidate)
                break
            previous = candidate

    if bracket is not None:
        lower, upper = sorted(
            bracket,
            key=lambda point: point.nematic_molecular_density,
        )
        for _ in range(max(60, 2 * coexistence_max_iterations)):
            midpoint_density = float(
                np.sqrt(
                    lower.nematic_molecular_density
                    * upper.nematic_molecular_density
                )
            )
            lower_distance = abs(
                np.log(midpoint_density / lower.nematic_molecular_density)
            )
            upper_distance = abs(
                np.log(upper.nematic_molecular_density / midpoint_density)
            )
            seed = lower if lower_distance <= upper_distance else upper
            seed_state = seed.nematic.result.state
            try:
                midpoint = evaluate(
                    nematic_density=midpoint_density,
                    isotropic_density_seed=seed.isotropic_molecular_density,
                    log_density_seed=np.log(seed_state.aggregate_densities),
                    log_alignment_seed=np.log(seed_state.alignment_parameters),
                    lambda_seed=seed.nematic.result.beta_lambda_1,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(
                abs(
                    np.log(
                        upper.nematic_molecular_density
                        / lower.nematic_molecular_density
                    )
                )
            )
            residual_history.append(midpoint.max_abs_residual)
            if abs(midpoint.pressure_residual) < abs(best.pressure_residual):
                best = midpoint
            if midpoint.max_abs_residual < coexistence_tolerance:
                best = midpoint
                break
            if lower.pressure_residual * midpoint.pressure_residual <= 0.0:
                upper = midpoint
            else:
                lower = midpoint

    finite_root_converged = bool(
        best.nematic.converged
        and best.max_abs_residual < coexistence_tolerance
        and best.isotropic_molecular_density < best.nematic_molecular_density
    )
    if finite_root_converged and not best.tail.normalizable:
        status = "gaussian_tail_non_normalizable"
    elif (
        finite_root_converged
        and best.tail.gaussian_validity_status
        == "gaussian_invalid_requires_wlc_scft"
    ):
        status = "gaussian_invalid_requires_wlc_scft"
    elif (
        finite_root_converged
        and best.tail.gaussian_validity_status
        == "gaussian_marginal_requires_wlc_check"
    ):
        status = "gaussian_marginal_requires_wlc_check"
    elif finite_root_converged:
        status = "gaussian_semiflexible_binodal_converged"
    elif branch_lost:
        status = "gaussian_ordered_branch_lost"
    else:
        status = "gaussian_coexistence_not_converged"
    return Chapter5GaussianSemiflexibleCoexistenceRoot(
        result=best,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=finite_root_converged,
        status=status,
    )


def chapter5_gaussian_semiflexible_nematic_fraction(
    root: Chapter5GaussianSemiflexibleCoexistenceRoot,
    total_molecular_density: float,
) -> float:
    """Return the nematic fraction from the one-component molecular lever rule."""

    rho_i = root.result.isotropic_molecular_density
    rho_n = root.result.nematic_molecular_density
    if rho_n <= rho_i:
        raise ValueError("nematic coexistence density must exceed isotropic density")
    fraction = (float(total_molecular_density) - rho_i) / (rho_n - rho_i)
    if fraction < -1e-12 or fraction > 1.0 + 1e-12:
        raise ValueError("total molecular density lies outside the coexistence tie line")
    return float(np.clip(fraction, 0.0, 1.0))


def _initial_gaussian_cutoff_seed(
    lengths: np.ndarray,
    molecular_density: float,
) -> tuple[np.ndarray, np.ndarray]:
    raw_densities = np.exp(-0.35 * (lengths - lengths[0]))
    densities = raw_densities * (
        molecular_density / float(np.dot(lengths, raw_densities))
    )
    alignments = 10.0 + 2.0 * lengths
    return np.log(densities), np.log(alignments)


def _extend_gaussian_cutoff_seed(
    previous: Chapter5GaussianSemiflexibleCutoffPoint,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    state = previous.root.result.nematic.result.state
    old_size = len(state.lengths)
    if len(lengths) <= old_size:
        raise ValueError("new cutoff must exceed the previous cutoff")
    old_log_densities = np.log(state.aggregate_densities)
    density_slope = (
        old_log_densities[-1] - old_log_densities[-2]
        if old_size >= 2
        else -0.35
    )
    extra_count = len(lengths) - old_size
    extra_density_logs = old_log_densities[-1] + density_slope * np.arange(
        1,
        extra_count + 1,
        dtype=float,
    )
    density_logs = np.concatenate([old_log_densities, extra_density_logs])
    densities = np.exp(density_logs)
    target_density = previous.root.result.nematic_molecular_density
    densities *= target_density / float(np.dot(lengths, densities))

    old_alignments = state.alignment_parameters
    alpha_infinity = previous.root.result.tail.alpha_infinity
    if np.isfinite(alpha_infinity):
        extra_alignments = np.full(extra_count, alpha_infinity, dtype=float)
    else:
        extra_alignments = np.full(extra_count, old_alignments[-1], dtype=float)
    alignments = np.concatenate([old_alignments, extra_alignments])
    return np.log(densities), np.log(alignments)


def diagnose_chapter5_gaussian_semiflexible_cutoff(
    persistence_length: float,
    length_cutoffs: tuple[int, ...],
    grid_points: int,
    azimuth_points: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 50,
    coexistence_max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    persistence_seed_points: tuple[
        Chapter5GaussianSemiflexibleCutoffPoint,
        ...,
    ] = (),
) -> tuple[Chapter5GaussianSemiflexibleCutoffPoint, ...]:
    """Continue finite-cutoff coexistence roots at one persistence length."""

    if not length_cutoffs or any(cutoff < 1 for cutoff in length_cutoffs):
        raise ValueError("length_cutoffs must contain positive integers")
    if any(
        right <= left
        for left, right in zip(length_cutoffs, length_cutoffs[1:])
    ):
        raise ValueError("length_cutoffs must be strictly increasing")
    grid = axisymmetric_grid(grid_points)
    rho_i = float(initial_isotropic_molecular_density)
    rho_n = float(initial_nematic_molecular_density)
    beta_lambda = -2.0
    seed_by_cutoff = {
        point.length_cutoff: point for point in persistence_seed_points
    }
    if length_cutoffs[0] in seed_by_cutoff:
        first_seed = seed_by_cutoff[length_cutoffs[0]]
        rho_i = first_seed.root.result.isotropic_molecular_density
        rho_n = first_seed.root.result.nematic_molecular_density
    points: list[Chapter5GaussianSemiflexibleCutoffPoint] = []
    for cutoff in length_cutoffs:
        lengths = np.arange(1, cutoff + 1, dtype=float)
        if points:
            log_densities, log_alignments = _extend_gaussian_cutoff_seed(
                points[-1],
                lengths,
            )
            beta_lambda = points[-1].root.result.nematic.result.beta_lambda_1
        elif cutoff in seed_by_cutoff:
            seed = seed_by_cutoff[cutoff]
            seed_state = seed.root.result.nematic.result.state
            log_densities = np.log(seed_state.aggregate_densities)
            log_alignments = np.log(seed_state.alignment_parameters)
            beta_lambda = seed.root.result.nematic.result.beta_lambda_1
        else:
            log_densities, log_alignments = _initial_gaussian_cutoff_seed(
                lengths,
                rho_n,
            )
        root = solve_chapter5_gaussian_semiflexible_coexistence(
            grid=grid,
            lengths=lengths,
            initial_isotropic_molecular_density=rho_i,
            initial_nematic_molecular_density=rho_n,
            initial_log_nematic_densities=log_densities,
            initial_log_alignment_parameters=log_alignments,
            initial_beta_lambda_1=beta_lambda,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            phase_tolerance=phase_tolerance,
            coexistence_tolerance=coexistence_tolerance,
            phase_max_iterations=phase_max_iterations,
            coexistence_max_iterations=coexistence_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )
        isotropic = root.result.isotropic
        nematic = root.result.nematic.result.state
        point = Chapter5GaussianSemiflexibleCutoffPoint(
            persistence_length=float(persistence_length),
            length_cutoff=cutoff,
            root=root,
            isotropic_mean_length=float(
                root.result.isotropic_molecular_density
                / isotropic.functional.aggregate_density
            ),
            nematic_mean_length=nematic.mean_length,
            terminal_molecular_weight=nematic.terminal_molecular_weight,
        )
        points.append(point)
        rho_i = root.result.isotropic_molecular_density
        rho_n = root.result.nematic_molecular_density
    return tuple(points)


def _relative_cutoff_change(left: float, right: float) -> float:
    return float(abs(right - left) / max(abs(left), abs(right), 1e-12))


def scan_chapter5_gaussian_semiflexible_persistence(
    persistence_lengths: tuple[float, ...],
    length_cutoffs: tuple[int, ...],
    grid_points: int,
    azimuth_points: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 50,
    coexistence_max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    terminal_weight_tolerance: float = 1e-4,
    cutoff_relative_tolerance: float = 1e-3,
) -> Chapter5GaussianSemiflexiblePersistenceScan:
    """Scan persistence and classify finite-cutoff versus infinite-tail closure."""

    if not persistence_lengths:
        raise ValueError("persistence_lengths must not be empty")
    if any(
        np.isnan(value) or value <= 0.0 for value in persistence_lengths
    ):
        raise ValueError("persistence_lengths must be positive or infinity")
    if any(
        right <= left
        for left, right in zip(
            persistence_lengths,
            persistence_lengths[1:],
        )
    ):
        raise ValueError("persistence_lengths must be strictly increasing")
    if (
        not np.isfinite(terminal_weight_tolerance)
        or terminal_weight_tolerance <= 0.0
    ):
        raise ValueError("terminal_weight_tolerance must be positive")
    if (
        not np.isfinite(cutoff_relative_tolerance)
        or cutoff_relative_tolerance <= 0.0
    ):
        raise ValueError("cutoff_relative_tolerance must be positive")

    all_points: list[Chapter5GaussianSemiflexibleCutoffPoint] = []
    previous_branch: tuple[Chapter5GaussianSemiflexibleCutoffPoint, ...] = ()
    for persistence_length in persistence_lengths:
        branch = diagnose_chapter5_gaussian_semiflexible_cutoff(
            persistence_length=persistence_length,
            length_cutoffs=length_cutoffs,
            grid_points=grid_points,
            azimuth_points=azimuth_points,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            initial_isotropic_molecular_density=(
                initial_isotropic_molecular_density
            ),
            initial_nematic_molecular_density=initial_nematic_molecular_density,
            phase_tolerance=phase_tolerance,
            coexistence_tolerance=coexistence_tolerance,
            phase_max_iterations=phase_max_iterations,
            coexistence_max_iterations=coexistence_max_iterations,
            finite_difference_step=finite_difference_step,
            persistence_seed_points=previous_branch,
        )
        all_points.extend(branch)
        previous_branch = branch

    finite_branches: list[
        tuple[Chapter5GaussianSemiflexibleCutoffPoint, ...]
    ] = []
    width = len(length_cutoffs)
    for index, persistence_length in enumerate(persistence_lengths):
        if np.isfinite(persistence_length):
            start = index * width
            finite_branches.append(tuple(all_points[start : start + width]))

    roots_closed = all(point.root.converged for point in all_points)
    cutoff_closed = bool(finite_branches and len(length_cutoffs) >= 2)
    marginal = False
    invalid = False
    if cutoff_closed:
        for branch in finite_branches:
            previous, current = branch[-2:]
            state = current.root.result.nematic.result.state
            changes = (
                _relative_cutoff_change(
                    previous.root.result.isotropic_molecular_density,
                    current.root.result.isotropic_molecular_density,
                ),
                _relative_cutoff_change(
                    previous.root.result.nematic_molecular_density,
                    current.root.result.nematic_molecular_density,
                ),
                _relative_cutoff_change(
                    previous.isotropic_mean_length,
                    current.isotropic_mean_length,
                ),
                _relative_cutoff_change(
                    previous.nematic_mean_length,
                    current.nematic_mean_length,
                ),
            )
            branch_closed = bool(
                current.root.converged
                and current.root.result.tail.normalizable
                and current.terminal_molecular_weight
                < terminal_weight_tolerance
                and max(changes) < cutoff_relative_tolerance
            )
            cutoff_closed = cutoff_closed and branch_closed
            marginal = marginal or (
                state.gaussian_validity_status
                == "gaussian_marginal_requires_wlc_check"
            )
            invalid = invalid or (
                state.gaussian_validity_status
                == "gaussian_invalid_requires_wlc_scft"
            )

    converged = bool(roots_closed and cutoff_closed and not invalid)
    if not roots_closed:
        status = "gaussian_coexistence_not_converged"
    elif invalid:
        status = "gaussian_invalid_requires_wlc_scft"
    elif not cutoff_closed:
        status = "gaussian_cutoff_not_converged"
    elif marginal:
        status = "gaussian_marginal_requires_wlc_check"
    else:
        status = "gaussian_semiflexible_binodal_converged"
    return Chapter5GaussianSemiflexiblePersistenceScan(
        points=tuple(all_points),
        persistence_lengths=tuple(float(value) for value in persistence_lengths),
        length_cutoffs=tuple(int(value) for value in length_cutoffs),
        converged=converged,
        status=status,
    )

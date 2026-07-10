"""Semiflexible Gaussian closure for the annealed Chapter 5 theory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import AngularGrid, normalize_odf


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

"""Annealed equilibrium-polymerization closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_binodal import (
    Chapter5PhaseFunctionalState,
    evaluate_chapter5_phase_functional,
)
from chromonic.odf import AngularGrid, uniform_odf


@dataclass(frozen=True)
class Chapter5AnnealedIsotropicState:
    """Exact finite-cutoff isotropic equilibrium-polymerization state."""

    functional: Chapter5PhaseFunctionalState
    beta_lambda_1: float
    geometric_ratio: float
    reaction_residuals: np.ndarray
    molecular_density_residual: float
    tail_exponent: float
    tail_normalizability_status: str


@dataclass(frozen=True)
class Chapter5AnnealedPhaseResidual:
    """Closed finite residual for annealed ``(H, beta lambda_1)``."""

    functional: Chapter5PhaseFunctionalState
    beta_lambda_1: float
    orientational_log_partition_factors: np.ndarray
    reaction_residuals: np.ndarray
    molecular_density_residual: float
    field_residual: np.ndarray
    residual_vector: np.ndarray
    max_field_residual: float
    max_abs_residual: float
    tail_exponent: float
    tail_normalizability_status: str


@dataclass(frozen=True)
class Chapter5AnnealedPhaseRoot:
    """Damped-Newton solution of one annealed phase residual."""

    result: Chapter5AnnealedPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5AnnealedCoexistenceResidual:
    """Multiplier and pressure residual between annealed I and N phases."""

    isotropic: Chapter5AnnealedIsotropicState
    nematic: Chapter5AnnealedPhaseRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tail_normalizable: bool


@dataclass(frozen=True)
class Chapter5AnnealedCoexistenceRoot:
    """Damped-Newton root of annealed I-N chemical and mechanical equilibrium."""

    result: Chapter5AnnealedCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


def _solve_finite_geometric_ratio(
    molecular_density: float,
    lengths: np.ndarray,
    beta_stacking_energy: float,
    tolerance: float = 1e-13,
) -> float:
    def residual(log_ratio: float) -> float:
        terms = np.exp(
            np.clip(
                -beta_stacking_energy + log_ratio * lengths,
                -745.0,
                700.0,
            )
        )
        return float(np.dot(lengths, terms) - molecular_density)

    lower = -80.0
    upper = 0.0
    while residual(upper) < 0.0:
        upper += 2.0
        if upper > 700.0 / float(lengths[-1]):
            raise RuntimeError("could not bracket annealed isotropic ratio")
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        value = residual(midpoint)
        if abs(value) < tolerance:
            return float(np.exp(midpoint))
        if value > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    return float(np.exp(0.5 * (lower + upper)))


def evaluate_chapter5_annealed_isotropic_state(
    grid: AngularGrid,
    molecular_density: float,
    length_cutoff: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int = 192,
) -> Chapter5AnnealedIsotropicState:
    """Evaluate the finite-cutoff isotropic branch at fixed molecular density."""

    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if length_cutoff < 1:
        raise ValueError("length_cutoff must be at least 1")
    lengths = np.arange(1, length_cutoff + 1, dtype=float)
    ratio = _solve_finite_geometric_ratio(
        molecular_density=molecular_density,
        lengths=lengths,
        beta_stacking_energy=beta * stacking_energy,
    )
    h0 = np.pi / 4.0
    beta_lambda = (
        -np.log(ratio)
        - 2.0 * excluded_volume_scale * molecular_density * h0
    )
    densities = np.exp(-beta * stacking_energy) * ratio**lengths
    distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    functional = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=distributions,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    reaction = functional.aggregate_chemical_potentials + beta_lambda * lengths
    mass_residual = float(np.dot(lengths, densities) - molecular_density)
    tail_exponent = float(np.log(ratio))
    tail_status = (
        "annealed_tail_normalizable"
        if tail_exponent < 0.0
        else "annealed_tail_non_normalizable"
    )
    return Chapter5AnnealedIsotropicState(
        functional=functional,
        beta_lambda_1=float(beta_lambda),
        geometric_ratio=float(ratio),
        reaction_residuals=reaction,
        molecular_density_residual=mass_residual,
        tail_exponent=tail_exponent,
        tail_normalizability_status=tail_status,
    )


def _annealed_distributions_from_field(
    grid: AngularGrid,
    lengths: np.ndarray,
    molecular_density: float,
    field: np.ndarray,
    excluded_volume_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    log_weights = (
        -2.0
        * excluded_volume_scale
        * molecular_density
        * lengths[:, None]
        * field[None, :]
    )
    row_shifts = np.max(log_weights, axis=1)
    shifted = np.exp(log_weights - row_shifts[:, None])
    shifted_norms = shifted @ grid.weights
    log_partition = row_shifts + np.log(shifted_norms)
    distributions = shifted / shifted_norms[:, None]
    return log_partition, distributions


def evaluate_chapter5_annealed_phase_residual(
    grid: AngularGrid,
    lengths: np.ndarray,
    molecular_density: float,
    field: np.ndarray,
    beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int = 192,
) -> Chapter5AnnealedPhaseResidual:
    """Evaluate the thesis field equation and one molecular constraint."""

    lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field, dtype=float)
    if lengths.ndim != 1 or lengths.size == 0 or np.any(lengths <= 0.0):
        raise ValueError("lengths must be a nonempty positive vector")
    if field.shape != grid.nodes.shape or not np.all(np.isfinite(field)):
        raise ValueError("field must be finite and match the angular grid")
    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    log_partition, distributions = _annealed_distributions_from_field(
        grid=grid,
        lengths=lengths,
        molecular_density=molecular_density,
        field=field,
        excluded_volume_scale=excluded_volume_scale,
    )
    log_densities = (
        -beta * stacking_energy - beta_lambda_1 * lengths + log_partition
    )
    if np.max(log_densities) > 700.0:
        raise ValueError("annealed aggregate densities overflowed")
    densities = np.exp(np.clip(log_densities, -745.0, 700.0))
    functional = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=distributions,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    mass_residual = float(np.dot(lengths, densities) - molecular_density)
    field_residual = field - functional.shared_onsager_field
    reaction_residuals = (
        functional.aggregate_chemical_potentials + beta_lambda_1 * lengths
    )
    residual_vector = np.concatenate([field_residual, [mass_residual]])
    tail_exponent = float(
        -beta_lambda_1
        - 2.0
        * excluded_volume_scale
        * molecular_density
        * np.min(field)
    )
    tail_status = (
        "annealed_tail_normalizable"
        if tail_exponent < 0.0
        else "annealed_tail_non_normalizable"
    )
    return Chapter5AnnealedPhaseResidual(
        functional=functional,
        beta_lambda_1=float(beta_lambda_1),
        orientational_log_partition_factors=log_partition,
        reaction_residuals=reaction_residuals,
        molecular_density_residual=mass_residual,
        field_residual=field_residual,
        residual_vector=residual_vector,
        max_field_residual=float(np.max(np.abs(field_residual))),
        max_abs_residual=float(np.max(np.abs(residual_vector))),
        tail_exponent=tail_exponent,
        tail_normalizability_status=tail_status,
    )


def solve_chapter5_annealed_phase_state(
    grid: AngularGrid,
    lengths: np.ndarray,
    molecular_density: float,
    initial_field: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    tolerance: float = 1e-8,
    max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    azimuth_points: int = 192,
) -> Chapter5AnnealedPhaseRoot:
    """Solve the finite annealed ``(H, beta lambda_1)`` equations."""

    vector = np.concatenate(
        [np.asarray(initial_field, dtype=float), [float(initial_beta_lambda_1)]]
    )

    def evaluate(candidate: np.ndarray) -> Chapter5AnnealedPhaseResidual:
        return evaluate_chapter5_annealed_phase_residual(
            grid=grid,
            lengths=lengths,
            molecular_density=molecular_density,
            field=candidate[:-1],
            beta_lambda_1=float(candidate[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            azimuth_points=azimuth_points,
        )

    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    converged = current.max_abs_residual < tolerance
    for _ in range(max_iterations):
        if converged:
            break
        base = current.residual_vector
        jacobian = np.empty((base.size, vector.size), dtype=float)
        for index in range(vector.size):
            step = finite_difference_step * max(1.0, abs(vector[index]))
            shifted = vector.copy()
            shifted[index] += step
            jacobian[:, index] = (evaluate(shifted).residual_vector - base) / step
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(16):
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
        converged = current.max_abs_residual < tolerance
    maximum_order = float(np.max(current.functional.order_parameters))
    if converged and maximum_order > 1e-3:
        status = "ordered_phase_converged"
    elif converged:
        status = "isotropic_phase_converged"
    else:
        status = "single_phase_residual_not_converged"
    return Chapter5AnnealedPhaseRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        status=status,
    )


def evaluate_chapter5_annealed_coexistence_residual(
    grid: AngularGrid,
    lengths: np.ndarray,
    log_isotropic_molecular_density: float,
    log_nematic_molecular_density: float,
    initial_nematic_field: np.ndarray,
    initial_nematic_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    phase_tolerance: float,
    phase_max_iterations: int,
    finite_difference_step: float,
    azimuth_points: int,
) -> Chapter5AnnealedCoexistenceResidual:
    """Evaluate equality of monomer chemical potential and pressure."""

    rho_i = float(np.exp(log_isotropic_molecular_density))
    rho_n = float(np.exp(log_nematic_molecular_density))
    isotropic = evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=rho_i,
        length_cutoff=len(lengths),
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    nematic = solve_chapter5_annealed_phase_state(
        grid=grid,
        lengths=lengths,
        molecular_density=rho_n,
        initial_field=initial_nematic_field,
        initial_beta_lambda_1=initial_nematic_beta_lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
        azimuth_points=azimuth_points,
    )
    multiplier = isotropic.beta_lambda_1 - nematic.result.beta_lambda_1
    pressure = (
        isotropic.functional.osmotic_pressure
        - nematic.result.functional.osmotic_pressure
    )
    vector = np.array([multiplier, pressure], dtype=float)
    tail_ok = (
        isotropic.tail_exponent < 0.0
        and nematic.result.tail_exponent < 0.0
    )
    return Chapter5AnnealedCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_molecular_density=rho_i,
        nematic_molecular_density=rho_n,
        multiplier_residual=float(multiplier),
        pressure_residual=float(pressure),
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        tail_normalizable=tail_ok,
    )


def solve_chapter5_annealed_coexistence_root(
    grid: AngularGrid,
    lengths: np.ndarray,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_nematic_field: np.ndarray,
    initial_nematic_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    phase_tolerance: float = 1e-7,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 30,
    coexistence_max_iterations: int = 20,
    finite_difference_step: float = 1e-4,
    azimuth_points: int = 192,
) -> Chapter5AnnealedCoexistenceRoot:
    """Solve the two-equation annealed isotropic-nematic coexistence root."""

    lengths = np.asarray(lengths, dtype=float)
    vector = np.log(
        np.array(
            [
                initial_isotropic_molecular_density,
                initial_nematic_molecular_density,
            ],
            dtype=float,
        )
    )
    seed_field = np.asarray(initial_nematic_field, dtype=float).copy()
    seed_lambda = float(initial_nematic_beta_lambda_1)

    def evaluate(
        candidate: np.ndarray,
        field_seed: np.ndarray,
        lambda_seed: float,
    ) -> Chapter5AnnealedCoexistenceResidual:
        return evaluate_chapter5_annealed_coexistence_residual(
            grid=grid,
            lengths=lengths,
            log_isotropic_molecular_density=float(candidate[0]),
            log_nematic_molecular_density=float(candidate[1]),
            initial_nematic_field=field_seed,
            initial_nematic_beta_lambda_1=lambda_seed,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )

    current = evaluate(vector, seed_field, seed_lambda)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(coexistence_max_iterations):
        ordered = (
            current.nematic.converged
            and current.nematic.result.functional.order_parameters.max() > 1e-3
        )
        if ordered and current.max_abs_residual < coexistence_tolerance:
            break
        seed_field = (
            current.nematic.result.functional.shared_onsager_field.copy()
        )
        seed_lambda = current.nematic.result.beta_lambda_1
        jacobian = np.empty((2, 2), dtype=float)
        for index in range(2):
            shifted = vector.copy()
            shifted[index] += finite_difference_step
            shifted_result = evaluate(shifted, seed_field, seed_lambda)
            jacobian[:, index] = (
                shifted_result.residual_vector - current.residual_vector
            ) / finite_difference_step
        delta = np.linalg.lstsq(jacobian, -current.residual_vector, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(16):
            candidate_vector = vector + damping * delta
            candidate = evaluate(candidate_vector, seed_field, seed_lambda)
            candidate_ordered = (
                candidate.nematic.converged
                and candidate.nematic.result.functional.order_parameters.max() > 1e-3
            )
            if (
                candidate_ordered
                and candidate.max_abs_residual < current.max_abs_residual
            ):
                vector = candidate_vector
                current = candidate
                accepted = True
                break
            damping *= 0.5
        step_history.append(float(damping * np.linalg.norm(delta)))
        residual_history.append(current.max_abs_residual)
        if not accepted:
            break

    ordered = (
        current.nematic.converged
        and current.nematic.result.functional.order_parameters.max() > 1e-3
    )
    finite_root_converged = (
        ordered and current.max_abs_residual < coexistence_tolerance
    )
    if finite_root_converged and not current.tail_normalizable:
        status = "annealed_tail_non_normalizable"
    elif finite_root_converged:
        status = "annealed_coexistence_converged"
    elif not ordered:
        status = "ordered_branch_lost"
    else:
        status = "coexistence_root_not_converged"
    return Chapter5AnnealedCoexistenceRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=finite_root_converged,
        status=status,
    )


def chapter5_annealed_nematic_fraction(
    root: Chapter5AnnealedCoexistenceRoot,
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

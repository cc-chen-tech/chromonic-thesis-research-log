"""Exact aggregate-length closure for the finite-modal annealed WLC model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    Chapter5WLCPropagatorState,
    evaluate_chapter5_wlc_propagator,
)


@dataclass(frozen=True)
class Chapter5WLCSpectralPopulation:
    """Exact population moments for all integer lengths above one cutoff."""

    minimum_length: int
    aggregate_density: float
    molecular_density: float
    second_length_moment: float
    molecular_mode_densities: np.ndarray
    total_segment_odf_coefficients: np.ndarray
    dominant_ratio: float
    tail_exponent: float


@dataclass(frozen=True)
class Chapter5WLCInfiniteIsotropicState:
    """Analytic infinite-length isotropic equilibrium-polymerization state."""

    molecular_density: float
    aggregate_density: float
    mean_length: float
    geometric_ratio: float
    lambda_effective: float
    physical_lambda: float
    constant_field: float
    tail_exponent: float
    excluded_free_energy_density: float
    free_energy_density: float
    osmotic_pressure: float


@dataclass(frozen=True)
class Chapter5WLCInfinitePhaseState:
    """Complete length-summed ingredients of one finite-modal WLC phase."""

    basis: Chapter5WLCBasis
    propagator: Chapter5WLCPropagatorState
    spectral_population: Chapter5WLCSpectralPopulation
    target_molecular_density: float
    molecular_density: float
    aggregate_density: float
    mean_length: float
    second_length_moment: float
    total_segment_odf_coefficients: np.ndarray
    field_coefficients: np.ndarray
    constant_field: float
    total_order_parameter: float
    excluded_free_energy_density: float
    maier_saupe_free_energy_density: float
    free_energy_density: float
    osmotic_pressure: float


@dataclass(frozen=True)
class Chapter5WLCInfinitePhaseResidual:
    """Infinite-length unified field and molecular-mass residual."""

    state: Chapter5WLCInfinitePhaseState
    lambda_effective: float
    physical_lambda: float
    field_residuals: np.ndarray
    relative_mass_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5WLCInfinitePhaseRoot:
    """Damped-Newton root of the infinite-length ordered WLC phase."""

    result: Chapter5WLCInfinitePhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


def _spectral_geometric_moments(
    exponents: np.ndarray,
    minimum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratios = np.exp(exponents)
    denominator = -np.expm1(exponents)
    powers = ratios**minimum_length
    counts = powers / denominator
    masses = (
        powers
        * (minimum_length - (minimum_length - 1.0) * ratios)
        / denominator**2
    )
    second = (
        powers
        * (
            minimum_length**2
            + (-2.0 * minimum_length**2 + 2.0 * minimum_length + 1.0)
            * ratios
            + (minimum_length - 1.0) ** 2 * ratios**2
        )
        / denominator**3
    )
    return counts, masses, second


def evaluate_chapter5_wlc_spectral_population(
    propagator: Chapter5WLCPropagatorState,
    lambda_effective: float,
    beta: float,
    stacking_energy: float,
    minimum_length: int = 1,
) -> Chapter5WLCSpectralPopulation:
    """Sum the exact finite-modal annealed population for ``n >= m``."""

    if isinstance(minimum_length, (bool, np.bool_)) or not isinstance(
        minimum_length, (int, np.integer)
    ):
        raise TypeError("minimum_length must be an integer")
    if minimum_length < 1:
        raise ValueError("minimum_length must be positive")
    if not np.isfinite(lambda_effective):
        raise ValueError("lambda_effective must be finite")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")

    exponents = propagator.eigenvalues - float(lambda_effective)
    dominant_exponent = float(np.max(exponents))
    if dominant_exponent >= 0.0:
        raise ValueError("the annealed WLC spectrum must be normalizable")
    counts, masses, second = _spectral_geometric_moments(
        exponents,
        int(minimum_length),
    )
    prefactor = float(np.exp(-beta * stacking_energy))
    projections = propagator.eigenvectors[0, :]
    projection_weights = projections**2
    aggregate_density = float(prefactor * np.dot(projection_weights, counts))
    molecular_density = float(prefactor * np.dot(projection_weights, masses))
    second_moment = float(prefactor * np.dot(projection_weights, second))
    if molecular_density <= 0.0 or not np.isfinite(molecular_density):
        raise ValueError("the spectral molecular population underflowed")

    gaps = exponents[:, None] - exponents[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(exponents[:, None]),
            np.abs(exponents[None, :]),
        ),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    divided = np.empty_like(gaps)
    numerator = counts[:, None] - counts[None, :]
    np.divide(numerator, gaps, out=divided, where=~near)
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    _, midpoint_masses, _ = _spectral_geometric_moments(
        midpoint[near],
        int(minimum_length),
    )
    divided[near] = midpoint_masses

    molecular_modes = np.empty(len(propagator.basis.degrees), dtype=float)
    for mode, tensor in enumerate(propagator.basis.gaunt_tensors):
        transformed = propagator.eigenvectors.T @ tensor @ propagator.eigenvectors
        molecular_modes[mode] = prefactor * np.einsum(
            "i,j,ij,ij->",
            projections,
            projections,
            divided,
            transformed,
            optimize=True,
        )
    if not np.isclose(
        molecular_modes[0],
        molecular_density,
        rtol=2e-12,
        atol=2e-14,
    ):
        raise RuntimeError("the spectral P0 mass identity did not close")
    return Chapter5WLCSpectralPopulation(
        minimum_length=int(minimum_length),
        aggregate_density=aggregate_density,
        molecular_density=molecular_density,
        second_length_moment=second_moment,
        molecular_mode_densities=molecular_modes,
        total_segment_odf_coefficients=molecular_modes / molecular_density,
        dominant_ratio=float(np.exp(dominant_exponent)),
        tail_exponent=dominant_exponent,
    )


def _validate_infinite_controls(
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    maier_saupe_strength: float = 0.0,
) -> tuple[float, float, float, float, float]:
    density = float(molecular_density)
    beta_value = float(beta)
    stacking = float(stacking_energy)
    excluded = float(excluded_volume_scale)
    meanfield = float(maier_saupe_strength)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(excluded) or excluded < 0.0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if not np.isfinite(meanfield) or meanfield < 0.0:
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
    return density, beta_value, stacking, excluded, meanfield


def evaluate_chapter5_wlc_infinite_isotropic_state(
    basis: Chapter5WLCBasis,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
) -> Chapter5WLCInfiniteIsotropicState:
    """Evaluate the exact geometric isotropic branch with no length cutoff."""

    density, beta_value, stacking, excluded, _ = _validate_infinite_controls(
        molecular_density,
        beta,
        stacking_energy,
        excluded_volume_scale,
    )
    prefactor = float(np.exp(-beta_value * stacking))
    mean_length = float(
        0.5 * (1.0 + np.sqrt(1.0 + 4.0 * density / prefactor))
    )
    ratio = float(1.0 - 1.0 / mean_length)
    lambda_effective = float(-np.log(ratio))
    constant_field = float(
        2.0 * excluded * density * basis.onsager_eigenvalues[0]
    )
    physical_lambda = float(lambda_effective - constant_field)
    aggregate_density = float(density / mean_length)
    excluded_free_energy = float(
        excluded * density**2 * basis.onsager_eigenvalues[0]
    )
    free_energy = float(
        -physical_lambda * density
        - aggregate_density
        - excluded_free_energy
    )
    return Chapter5WLCInfiniteIsotropicState(
        molecular_density=density,
        aggregate_density=aggregate_density,
        mean_length=mean_length,
        geometric_ratio=ratio,
        lambda_effective=lambda_effective,
        physical_lambda=physical_lambda,
        constant_field=constant_field,
        tail_exponent=float(np.log(ratio)),
        excluded_free_energy_density=excluded_free_energy,
        free_energy_density=free_energy,
        osmotic_pressure=float(aggregate_density + excluded_free_energy),
    )


def evaluate_chapter5_wlc_infinite_phase_residual(
    basis: Chapter5WLCBasis,
    molecular_density: float,
    field_coefficients: np.ndarray,
    lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCInfinitePhaseResidual:
    """Evaluate the exact length-summed unified WLC phase equations."""

    density, beta_value, stacking, excluded, meanfield_strength = (
        _validate_infinite_controls(
            molecular_density,
            beta,
            stacking_energy,
            excluded_volume_scale,
            maier_saupe_strength,
        )
    )
    field = np.asarray(field_coefficients, dtype=float)
    expected_modes = len(basis.degrees) - 1
    if field.shape != (expected_modes,) or np.any(~np.isfinite(field)):
        raise ValueError("field_coefficients must contain finite nonconstant modes")
    if not np.isfinite(lambda_effective):
        raise ValueError("lambda_effective must be finite")
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=field,
        persistence_length=persistence_length,
    )
    population = evaluate_chapter5_wlc_spectral_population(
        propagator=propagator,
        lambda_effective=lambda_effective,
        beta=beta_value,
        stacking_energy=stacking,
    )
    modes = population.total_segment_odf_coefficients
    field_residuals = (
        field
        - 2.0
        * excluded
        * density
        * basis.onsager_eigenvalues[1:]
        * modes[1:]
    )
    if len(field_residuals):
        field_residuals[0] += (
            meanfield_strength * density * modes[1] / 5.0
        )
    relative_mass = float((population.molecular_density - density) / density)
    residual_vector = np.concatenate([field_residuals, [relative_mass]])
    if np.any(~np.isfinite(residual_vector)):
        raise ValueError("infinite WLC phase residual is not finite")
    constant_field = float(
        2.0 * excluded * density * basis.onsager_eigenvalues[0]
    )
    physical_lambda = float(lambda_effective - constant_field)
    order_parameter = (
        float(modes[1] / np.sqrt(5.0)) if len(modes) > 1 else 0.0
    )
    excluded_free_energy = float(
        excluded
        * density**2
        * np.dot(basis.onsager_eigenvalues, modes**2)
    )
    maier_saupe_free_energy = float(
        -0.5 * meanfield_strength * density**2 * order_parameter**2
    )
    free_energy = float(
        -physical_lambda * population.molecular_density
        - population.aggregate_density
        - excluded_free_energy
        - maier_saupe_free_energy
    )
    state = Chapter5WLCInfinitePhaseState(
        basis=basis,
        propagator=propagator,
        spectral_population=population,
        target_molecular_density=density,
        molecular_density=population.molecular_density,
        aggregate_density=population.aggregate_density,
        mean_length=population.molecular_density / population.aggregate_density,
        second_length_moment=population.second_length_moment,
        total_segment_odf_coefficients=modes,
        field_coefficients=field.copy(),
        constant_field=constant_field,
        total_order_parameter=order_parameter,
        excluded_free_energy_density=excluded_free_energy,
        maier_saupe_free_energy_density=maier_saupe_free_energy,
        free_energy_density=free_energy,
        osmotic_pressure=float(
            population.aggregate_density
            + excluded_free_energy
            + maier_saupe_free_energy
        ),
    )
    return Chapter5WLCInfinitePhaseResidual(
        state=state,
        lambda_effective=float(lambda_effective),
        physical_lambda=physical_lambda,
        field_residuals=field_residuals,
        relative_mass_residual=relative_mass,
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def _solve_infinite_damped_newton(
    initial_vector: np.ndarray,
    evaluate,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
) -> tuple[
    Chapter5WLCInfinitePhaseResidual,
    tuple[float, ...],
    tuple[float, ...],
]:
    vector = np.asarray(initial_vector, dtype=float).copy()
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
        for _ in range(24):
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
    return current, tuple(residual_history), tuple(step_history)


def solve_chapter5_wlc_infinite_phase(
    basis: Chapter5WLCBasis,
    molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
    require_ordered: bool = True,
) -> Chapter5WLCInfinitePhaseRoot:
    """Solve the exact infinite-length phase at fixed molecular density."""

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    field = np.asarray(initial_field_coefficients, dtype=float)
    initial = np.concatenate([field, [float(initial_lambda_effective)]])

    def evaluate(vector: np.ndarray) -> Chapter5WLCInfinitePhaseResidual:
        return evaluate_chapter5_wlc_infinite_phase_residual(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=vector[:-1],
            lambda_effective=float(vector[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )

    result, residual_history, step_history = _solve_infinite_damped_newton(
        initial,
        evaluate,
        tolerance,
        max_iterations,
        finite_difference_step,
    )
    residual_closed = result.max_abs_residual < tolerance
    ordered = abs(result.state.total_order_parameter) > 1e-4
    converged = bool(residual_closed and (ordered or not require_ordered))
    if converged:
        status = "wlc_infinite_phase_converged"
    elif residual_closed and require_ordered:
        status = "wlc_infinite_ordered_branch_lost"
    else:
        status = "wlc_infinite_phase_not_converged"
    return Chapter5WLCInfinitePhaseRoot(
        result=result,
        residual_norm_history=residual_history,
        step_norm_history=step_history,
        iterations=len(step_history),
        converged=converged,
        status=status,
    )

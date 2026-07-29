"""Exact aggregate-length closure for the finite-modal annealed WLC model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    Chapter5WLCPropagatorState,
    _orthogonal_similarity_transform,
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


@dataclass(frozen=True)
class Chapter5WLCInfiniteCoexistenceResidual:
    """Chemical and mechanical residual of one infinite I-N pair."""

    isotropic: Chapter5WLCInfiniteIsotropicState
    nematic: Chapter5WLCInfinitePhaseRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tails_normalizable: bool


@dataclass(frozen=True)
class Chapter5WLCInfiniteCoexistenceRoot:
    """Branch-preserving infinite-length WLC binodal root."""

    result: Chapter5WLCInfiniteCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str
    transition_direction: str
    candidate_root_count: int
    candidate_transition_directions: tuple[str, ...]
    candidate_density_brackets: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Chapter5WLCInfiniteParentState:
    """Parent composition reconstructed from one exact-in-length I-N tie line."""

    coexistence_root: Chapter5WLCInfiniteCoexistenceRoot
    parent_molecular_density: float
    isotropic_molecular_density: float
    nematic_molecular_density: float
    isotropic_fraction: float
    nematic_fraction: float
    reconstructed_parent_molecular_density: float
    lever_residual: float
    inside_coexistence_tie_line: bool
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCInfiniteParentResidual:
    """Unified internal, coexistence, and parent lever residual."""

    coexistence_root: Chapter5WLCInfiniteCoexistenceRoot
    parent_state: Chapter5WLCInfiniteParentState
    supplied_isotropic_fraction: float
    supplied_nematic_fraction: float
    phase_fraction_jacobian: float
    lever_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    block_triangular_reduction_closed: bool
    closed: bool
    status: str


def evaluate_chapter5_wlc_infinite_parent_state(
    root: Chapter5WLCInfiniteCoexistenceRoot,
    parent_molecular_density: float,
) -> Chapter5WLCInfiniteParentState:
    """Apply the one-conserved-density lever rule to converged binodal endpoints."""

    if not isinstance(root, Chapter5WLCInfiniteCoexistenceRoot):
        raise TypeError("root must be a Chapter5WLCInfiniteCoexistenceRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    if not root.result.tails_normalizable:
        raise ValueError("root must have normalizable aggregate-length tails")
    if isinstance(parent_molecular_density, (bool, np.bool_)) or not isinstance(
        parent_molecular_density,
        (Real, np.integer, np.floating),
    ):
        raise TypeError("parent molecular density must be a finite real scalar")
    parent_density = float(parent_molecular_density)
    if not math.isfinite(parent_density):
        raise ValueError("parent molecular density must be a finite real scalar")

    rho_i = float(root.result.isotropic_molecular_density)
    rho_n = float(root.result.nematic_molecular_density)
    if not (
        math.isfinite(rho_i)
        and math.isfinite(rho_n)
        and 0.0 < rho_i < rho_n
    ):
        raise ValueError("coexistence densities must be positive and ordered")
    scale = max(1.0, abs(rho_i), abs(rho_n), abs(parent_density))
    density_tolerance = 64.0 * np.finfo(float).eps * scale
    if (
        parent_density < rho_i - density_tolerance
        or parent_density > rho_n + density_tolerance
    ):
        raise ValueError(
            "parent molecular density lies outside the coexistence tie line"
        )
    fraction = (parent_density - rho_i) / (rho_n - rho_i)
    nematic_fraction = float(np.clip(fraction, 0.0, 1.0))
    isotropic_fraction = float(1.0 - nematic_fraction)
    reconstructed = float(
        isotropic_fraction * rho_i + nematic_fraction * rho_n
    )
    lever_residual = float(reconstructed - parent_density)
    inside = bool(
        rho_i - density_tolerance
        <= parent_density
        <= rho_n + density_tolerance
        and 0.0 <= nematic_fraction <= 1.0
    )
    closed = bool(inside and abs(lever_residual) <= density_tolerance)
    return Chapter5WLCInfiniteParentState(
        coexistence_root=root,
        parent_molecular_density=parent_density,
        isotropic_molecular_density=rho_i,
        nematic_molecular_density=rho_n,
        isotropic_fraction=isotropic_fraction,
        nematic_fraction=nematic_fraction,
        reconstructed_parent_molecular_density=reconstructed,
        lever_residual=lever_residual,
        inside_coexistence_tie_line=inside,
        closed=closed,
        status=(
            "chapter5_wlc_infinite_parent_state_closed"
            if closed
            else "chapter5_wlc_infinite_parent_state_open"
        ),
    )


def evaluate_chapter5_wlc_infinite_parent_residual(
    root: Chapter5WLCInfiniteCoexistenceRoot,
    parent_molecular_density: float,
    nematic_fraction: float,
    residual_tolerance: float = 1e-7,
) -> Chapter5WLCInfiniteParentResidual:
    """Assemble the square parent-controlled two-phase residual.

    The ordered-phase internal equations and the two endpoint coexistence
    equations do not depend on the phase fraction.  The remaining conservation
    equation is affine in that fraction, with derivative ``rho_N-rho_I``.
    Consequently the monolithic Jacobian is block triangular and the lever
    equation can be solved exactly after the endpoint root without changing
    that root.
    """

    parent = evaluate_chapter5_wlc_infinite_parent_state(
        root,
        parent_molecular_density,
    )
    if isinstance(nematic_fraction, (bool, np.bool_)) or not isinstance(
        nematic_fraction,
        (Real, np.integer, np.floating),
    ):
        raise TypeError("nematic_fraction must be a finite real scalar")
    fraction = float(nematic_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("nematic_fraction must lie in the closed unit interval")
    if (
        isinstance(residual_tolerance, (bool, np.bool_))
        or not isinstance(
            residual_tolerance,
            (Real, np.integer, np.floating),
        )
    ):
        raise TypeError("residual_tolerance must be a finite positive real scalar")
    tolerance = float(residual_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(
            "residual_tolerance must be a finite positive real scalar"
        )

    coexistence = root.result
    rho_i = float(coexistence.isotropic_molecular_density)
    rho_n = float(coexistence.nematic_molecular_density)
    density_gap = float(rho_n - rho_i)
    isotropic_fraction = float(1.0 - fraction)
    lever_residual = float(
        isotropic_fraction * rho_i
        + fraction * rho_n
        - parent.parent_molecular_density
    )
    phase_residuals = np.asarray(
        coexistence.nematic.result.residual_vector,
        dtype=float,
    )
    coexistence_residuals = np.asarray(
        coexistence.residual_vector,
        dtype=float,
    )
    residual_vector = np.concatenate(
        [phase_residuals, coexistence_residuals, [lever_residual]]
    )
    if np.any(~np.isfinite(residual_vector)):
        raise ValueError("unified parent residual is not finite")
    block_closed = bool(
        root.converged
        and coexistence.tails_normalizable
        and math.isfinite(density_gap)
        and density_gap > 0.0
    )
    maximum = float(np.max(np.abs(residual_vector)))
    closed = bool(
        block_closed
        and parent.inside_coexistence_tie_line
        and maximum <= tolerance
    )
    return Chapter5WLCInfiniteParentResidual(
        coexistence_root=root,
        parent_state=parent,
        supplied_isotropic_fraction=isotropic_fraction,
        supplied_nematic_fraction=fraction,
        phase_fraction_jacobian=density_gap,
        lever_residual=lever_residual,
        residual_vector=residual_vector,
        max_abs_residual=maximum,
        block_triangular_reduction_closed=block_closed,
        closed=closed,
        status=(
            "chapter5_wlc_infinite_parent_residual_closed"
            if closed
            else "chapter5_wlc_infinite_parent_residual_open"
        ),
    )


def spectral_geometric_moments(
    exponents: np.ndarray,
    minimum_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return count, mass, and second moments for ``n >= minimum_length``.

    Each returned array is evaluated elementwise for the geometric spectral
    population with exponent ``x < 0``: ``sum_n exp(n*x)``,
    ``sum_n n*exp(n*x)``, and ``sum_n n**2*exp(n*x)``.
    """
    ratios = np.exp(exponents)
    denominator = -np.expm1(exponents)
    powers = np.exp(float(minimum_length) * exponents)
    counts = powers / denominator
    masses = powers * (
        minimum_length / denominator + ratios / denominator**2
    )
    second = (
        powers
        * (
            minimum_length**2 / denominator
            + 2.0 * minimum_length * ratios / denominator**2
            + ratios * (1.0 + ratios) / denominator**3
        )
    )
    return counts, masses, second


def spectral_geometric_divided_difference(
    exponents: np.ndarray,
    minimum_length: int,
) -> np.ndarray:
    """Return the geometric-count divided difference for every exponent pair.

    Near coincident exponents use the midpoint mass limit when their gap is at
    most ``sqrt(eps) * max(min(abs(x), abs(y)), tiny)``; all other pairs use
    the direct count quotient.
    """
    counts, _, _ = spectral_geometric_moments(
        exponents,
        minimum_length,
    )
    gaps = exponents[:, None] - exponents[None, :]
    pole_distance = np.minimum(
        np.abs(exponents[:, None]),
        np.abs(exponents[None, :]),
    )
    near = np.abs(gaps) <= np.sqrt(np.finfo(float).eps) * np.maximum(
        pole_distance,
        np.finfo(float).tiny,
    )
    divided = np.empty_like(gaps)
    numerator = counts[:, None] - counts[None, :]
    np.divide(numerator, gaps, out=divided, where=~near)
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    _, midpoint_masses, _ = spectral_geometric_moments(
        midpoint[near],
        minimum_length,
    )
    divided[near] = midpoint_masses
    return divided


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
    counts, masses, second = spectral_geometric_moments(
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

    divided = spectral_geometric_divided_difference(
        exponents,
        int(minimum_length),
    )

    molecular_modes = np.empty(len(propagator.basis.degrees), dtype=float)
    for mode, tensor in enumerate(propagator.basis.gaunt_tensors):
        transformed = _orthogonal_similarity_transform(
            propagator.eigenvectors,
            tensor,
        )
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


def _solve_infinite_isotropic_density_for_physical_lambda(
    basis: Chapter5WLCBasis,
    target_physical_lambda: float,
    initial_molecular_density: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
) -> Chapter5WLCInfiniteIsotropicState:
    if not np.isfinite(target_physical_lambda):
        raise ValueError("target_physical_lambda must be finite")

    def state_at(density: float) -> Chapter5WLCInfiniteIsotropicState:
        return evaluate_chapter5_wlc_infinite_isotropic_state(
            basis=basis,
            molecular_density=density,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
        )

    lower = min(1e-10, 0.01 * float(initial_molecular_density))
    upper = max(1.0, float(initial_molecular_density))
    while state_at(lower).physical_lambda < target_physical_lambda:
        lower *= 0.1
        if lower < np.finfo(float).tiny:
            raise RuntimeError("could not bracket the infinite isotropic multiplier")
    while state_at(upper).physical_lambda > target_physical_lambda:
        upper *= 2.0
        if upper > 1e8:
            raise RuntimeError("could not bracket the infinite isotropic multiplier")
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        state = state_at(midpoint)
        residual = state.physical_lambda - target_physical_lambda
        if abs(residual) < 1e-13:
            return state
        if residual > 0.0:
            lower = midpoint
        else:
            upper = midpoint
    return state_at(0.5 * (lower + upper))


def evaluate_chapter5_wlc_infinite_coexistence_point(
    basis: Chapter5WLCBasis,
    nematic_molecular_density: float,
    initial_isotropic_molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-9,
    phase_max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCInfiniteCoexistenceResidual:
    """Eliminate exact isotropic multiplier equality at one N density."""

    nematic = solve_chapter5_wlc_infinite_phase(
        basis=basis,
        molecular_density=nematic_molecular_density,
        initial_field_coefficients=initial_field_coefficients,
        initial_lambda_effective=initial_lambda_effective,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        persistence_length=persistence_length,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
        maier_saupe_strength=maier_saupe_strength,
        require_ordered=True,
    )
    if not nematic.converged:
        raise RuntimeError("the infinite ordered WLC branch was lost")
    isotropic = _solve_infinite_isotropic_density_for_physical_lambda(
        basis=basis,
        target_physical_lambda=nematic.result.physical_lambda,
        initial_molecular_density=initial_isotropic_molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
    )
    multiplier = float(isotropic.physical_lambda - nematic.result.physical_lambda)
    pressure = float(
        isotropic.osmotic_pressure - nematic.result.state.osmotic_pressure
    )
    vector = np.array([multiplier, pressure], dtype=float)
    tails_normalizable = bool(
        isotropic.tail_exponent < 0.0
        and nematic.result.state.spectral_population.tail_exponent < 0.0
    )
    return Chapter5WLCInfiniteCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_molecular_density=isotropic.molecular_density,
        nematic_molecular_density=float(nematic_molecular_density),
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        tails_normalizable=tails_normalizable,
    )


def solve_chapter5_wlc_infinite_coexistence(
    basis: Chapter5WLCBasis,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-9,
    coexistence_tolerance: float = 1e-7,
    phase_max_iterations: int = 60,
    coexistence_max_iterations: int = 80,
    finite_difference_step: float = 1e-5,
    density_step: float = 0.05,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCInfiniteCoexistenceRoot:
    """Continue and bisect the ordered infinite-length WLC binodal."""

    if not np.isfinite(coexistence_tolerance) or coexistence_tolerance <= 0.0:
        raise ValueError("coexistence_tolerance must be finite and positive")
    if coexistence_max_iterations < 1:
        raise ValueError("coexistence_max_iterations must be positive")
    if not np.isfinite(density_step) or not 0.0 < density_step < 0.25:
        raise ValueError("density_step must lie strictly between zero and 0.25")

    def evaluate(
        nematic_density: float,
        isotropic_seed: float,
        phase_seed: Chapter5WLCInfinitePhaseResidual | None = None,
    ) -> Chapter5WLCInfiniteCoexistenceResidual:
        field_seed = np.asarray(initial_field_coefficients, dtype=float)
        lambda_seed = float(initial_lambda_effective)
        if phase_seed is not None:
            field_seed = phase_seed.state.field_coefficients
            lambda_seed = phase_seed.lambda_effective
        return evaluate_chapter5_wlc_infinite_coexistence_point(
            basis=basis,
            nematic_molecular_density=nematic_density,
            initial_isotropic_molecular_density=isotropic_seed,
            initial_field_coefficients=field_seed,
            initial_lambda_effective=lambda_seed,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            maier_saupe_strength=maier_saupe_strength,
        )

    current = evaluate(
        float(initial_nematic_molecular_density),
        float(initial_isotropic_molecular_density),
    )
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    candidate_brackets: list[tuple[
        Chapter5WLCInfiniteCoexistenceResidual,
        Chapter5WLCInfiniteCoexistenceResidual,
    ]] = []
    selected_bracket: tuple[
        Chapter5WLCInfiniteCoexistenceResidual,
        Chapter5WLCInfiniteCoexistenceResidual,
    ] | None = None
    branch_lost = False

    for factor in (1.0 - density_step, 1.0 + density_step):
        previous = current
        for _ in range(coexistence_max_iterations):
            candidate_density = previous.nematic_molecular_density * factor
            if not 1e-4 < candidate_density < 100.0:
                break
            try:
                candidate = evaluate(
                    candidate_density,
                    previous.isotropic_molecular_density,
                    previous.nematic.result,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(abs(np.log(factor)))
            residual_history.append(candidate.max_abs_residual)
            if previous.pressure_residual * candidate.pressure_residual <= 0.0:
                lower, upper = sorted(
                    (previous, candidate),
                    key=lambda point: point.nematic_molecular_density,
                )
                candidate_brackets.append((lower, upper))
                if (
                    lower.pressure_residual >= 0.0
                    and upper.pressure_residual <= 0.0
                ):
                    selected_bracket = (lower, upper)
                    break
            previous = candidate
        if selected_bracket is not None:
            break

    # A sharply ordered branch can terminate before the default continuation
    # step even when the supplied seed is already close to coexistence. Probe
    # progressively smaller symmetric neighborhoods before leaving such a root
    # unclassified.
    if selected_bracket is None:
        for local_step in (
            0.5 * density_step,
            0.2 * density_step,
            0.1 * density_step,
        ):
            try:
                lower = evaluate(
                    current.nematic_molecular_density * (1.0 - local_step),
                    current.isotropic_molecular_density,
                    current.nematic.result,
                )
                upper = evaluate(
                    current.nematic_molecular_density * (1.0 + local_step),
                    current.isotropic_molecular_density,
                    current.nematic.result,
                )
            except RuntimeError:
                branch_lost = True
                continue
            step_history.extend((local_step, local_step))
            residual_history.extend(
                (lower.max_abs_residual, upper.max_abs_residual)
            )
            if lower.pressure_residual * upper.pressure_residual <= 0.0:
                candidate_brackets.append((lower, upper))
                if (
                    lower.pressure_residual >= 0.0
                    and upper.pressure_residual <= 0.0
                ):
                    selected_bracket = (lower, upper)
                    break

    best = current
    if selected_bracket is not None:
        lower, upper = sorted(
            selected_bracket,
            key=lambda point: point.nematic_molecular_density,
        )
        best = min(
            (lower, upper),
            key=lambda point: point.max_abs_residual,
        )
        for _ in range(coexistence_max_iterations):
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
            midpoint = evaluate(
                midpoint_density,
                seed.isotropic_molecular_density,
                seed.nematic.result,
            )
            step_history.append(
                abs(
                    np.log(
                        upper.nematic_molecular_density
                        / lower.nematic_molecular_density
                    )
                )
            )
            residual_history.append(midpoint.max_abs_residual)
            if midpoint.max_abs_residual < best.max_abs_residual:
                best = midpoint
            if midpoint.max_abs_residual < coexistence_tolerance:
                best = midpoint
                break
            if lower.pressure_residual * midpoint.pressure_residual <= 0.0:
                upper = midpoint
            else:
                lower = midpoint

    converged = bool(
        best.max_abs_residual < coexistence_tolerance
        and best.tails_normalizable
        and best.isotropic_molecular_density < best.nematic_molecular_density
        and best.nematic.result.state.total_order_parameter > 1e-4
    )
    transition_direction = (
        "isotropic_to_nematic"
        if selected_bracket is not None
        else "unclassified"
    )
    candidate_transition_directions = tuple(
        (
            "isotropic_to_nematic"
            if lower.pressure_residual >= 0.0
            and upper.pressure_residual <= 0.0
            else "nematic_to_isotropic"
        )
        for lower, upper in candidate_brackets
    )
    if converged:
        status = "wlc_infinite_low_density_binodal_converged"
    elif not best.tails_normalizable:
        status = "wlc_infinite_tail_non_normalizable"
    elif branch_lost and selected_bracket is None:
        status = "wlc_infinite_ordered_branch_lost"
    else:
        status = "wlc_infinite_coexistence_not_converged"
    return Chapter5WLCInfiniteCoexistenceRoot(
        result=best,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        status=status,
        transition_direction=transition_direction,
        candidate_root_count=len(candidate_brackets),
        candidate_transition_directions=candidate_transition_directions,
        candidate_density_brackets=tuple(
            (
                float(lower.nematic_molecular_density),
                float(upper.nematic_molecular_density),
            )
            for lower, upper in candidate_brackets
        ),
    )

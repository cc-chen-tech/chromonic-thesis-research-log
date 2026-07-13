"""Exact-infinite annealed rigid-spherocylinder theory on the full sphere."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter6_spherical_entropy import (
    Chapter6SphereQuadrature,
    chapter6_spherical_onsager_actions,
    chapter6_spherical_orientation_tensors,
    validate_chapter6_sphere_quadrature,
)


@dataclass(frozen=True)
class Chapter6SphericalAnnealedPopulation:
    """All aggregate-length moments summed pointwise on the sphere."""

    quadrature: Chapter6SphereQuadrature
    molecular_density: float
    log_ratios: np.ndarray
    ratios: np.ndarray
    amplitude: float
    aggregate_orientation_density: np.ndarray
    molecular_orientation_density: np.ndarray
    second_moment_orientation_density: np.ndarray
    aggregate_density: float
    second_length_moment: float
    mean_length: float
    tail_gap: float
    apolarity_error: float


@dataclass(frozen=True)
class Chapter6SphericalAnnealedState:
    """Unified thermodynamic ledger for one annealed full-sphere state."""

    population: Chapter6SphericalAnnealedPopulation
    beta: float
    stacking_energy: float
    rod_diameter: float
    maier_saupe_strength: float
    onsager_action: np.ndarray
    p2_action: np.ndarray
    total_orientation_tensor: np.ndarray
    angular_pair_average: float
    p2_pair_average: float
    stacking_free_energy_density: float
    ideal_free_energy_density: float
    orientation_independent_hard_free_energy_density: float
    angular_hard_free_energy_density: float
    hard_free_energy_density: float
    maier_saupe_free_energy_density: float
    free_energy_density: float
    amplitude_residual: float
    local_lambda_multipliers: np.ndarray
    lambda_multiplier: float
    beta_monomer_chemical_potential: float
    field_residuals: np.ndarray
    max_field_residual: float
    max_stationarity_residual: float
    virial_osmotic_pressure: float
    legendre_osmotic_pressure: float
    pressure_identity_error: float


@dataclass(frozen=True)
class Chapter6SphericalAnnealedRoot:
    """Backtracked stationary root of the annealed full-sphere equations."""

    state: Chapter6SphericalAnnealedState
    free_energy_history: tuple[float, ...]
    stationarity_history: tuple[float, ...]
    accepted_mix_history: tuple[float, ...]
    iterations: int
    stationary: bool
    status: str


def evaluate_chapter6_spherical_annealed_population(
    quadrature: Chapter6SphereQuadrature,
    molecular_density: float,
    log_ratios: np.ndarray,
) -> Chapter6SphericalAnnealedPopulation:
    """Sum `psi_n(u)=a r(u)^n` exactly for every integer `n>=1`."""

    point_count = validate_chapter6_sphere_quadrature(quadrature)
    density = float(molecular_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    logs = np.asarray(log_ratios, dtype=float)
    if logs.shape != (point_count,) or np.any(~np.isfinite(logs)):
        raise ValueError("log_ratios must be one finite full-sphere field")
    apolarity_error = float(
        np.max(np.abs(logs - logs[quadrature.antipodal_indices]))
    )
    if apolarity_error > 1e-12:
        raise ValueError("log_ratios must be apolar")
    maximum = float(np.max(logs))
    if maximum >= 0.0:
        raise ValueError("every annealed log ratio must be strictly negative")

    ratios = np.exp(logs)
    denominators = -np.expm1(logs)
    raw_aggregate = ratios / denominators
    raw_molecular = ratios / denominators**2
    raw_second = ratios * (1.0 + ratios) / denominators**3
    raw_mass = float(np.dot(quadrature.weights, raw_molecular))
    if not np.isfinite(raw_mass) or raw_mass <= 0.0:
        raise ValueError("annealed molecular population underflowed")
    amplitude = float(density / raw_mass)
    aggregate_orientation = amplitude * raw_aggregate
    molecular_orientation = amplitude * raw_molecular
    second_orientation = amplitude * raw_second
    aggregate_density = float(
        np.dot(quadrature.weights, aggregate_orientation)
    )
    second_moment = float(
        np.dot(quadrature.weights, second_orientation)
    )
    return Chapter6SphericalAnnealedPopulation(
        quadrature=quadrature,
        molecular_density=float(
            np.dot(quadrature.weights, molecular_orientation)
        ),
        log_ratios=logs.copy(),
        ratios=ratios,
        amplitude=amplitude,
        aggregate_orientation_density=aggregate_orientation,
        molecular_orientation_density=molecular_orientation,
        second_moment_orientation_density=second_orientation,
        aggregate_density=aggregate_density,
        second_length_moment=second_moment,
        mean_length=float(density / aggregate_density),
        tail_gap=-maximum,
        apolarity_error=apolarity_error,
    )


def _positive(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _apolarized(
    quadrature: Chapter6SphereQuadrature,
    field: np.ndarray,
) -> np.ndarray:
    return 0.5 * (
        field + field[quadrature.antipodal_indices]
    )


def evaluate_chapter6_spherical_annealed_state(
    quadrature: Chapter6SphereQuadrature,
    molecular_density: float,
    log_ratios: np.ndarray,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    maier_saupe_strength: float = 0.0,
    kernel_block_size: int = 128,
) -> Chapter6SphericalAnnealedState:
    """Evaluate the exact all-length full-sphere free energy and residuals."""

    population = evaluate_chapter6_spherical_annealed_population(
        quadrature,
        molecular_density,
        log_ratios,
    )
    beta_value = _positive(beta, "beta")
    diameter = _positive(rod_diameter, "rod_diameter")
    stacking = float(stacking_energy)
    strength = float(maier_saupe_strength)
    if not np.isfinite(stacking):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("maier_saupe_strength must be finite and nonnegative")

    weights = quadrature.weights
    aggregate_orientation = population.aggregate_orientation_density
    molecular_orientation = population.molecular_orientation_density
    aggregate_density = population.aggregate_density
    density = population.molecular_density
    onsager_action = chapter6_spherical_onsager_actions(
        quadrature,
        molecular_orientation[None, :],
        block_size=kernel_block_size,
    )[0]
    onsager_action = _apolarized(quadrature, onsager_action)
    raw_tensor = chapter6_spherical_orientation_tensors(
        quadrature,
        molecular_orientation[None, :],
    )[0]
    node_tensors = (
        1.5
        * np.einsum(
            "ni,nj->nij",
            quadrature.directions,
            quadrature.directions,
        )
        - 0.5 * np.eye(3)[None, :, :]
    )
    p2_action = (2.0 / 3.0) * np.einsum(
        "nij,ij->n",
        node_tensors,
        raw_tensor,
    )
    p2_action = _apolarized(quadrature, p2_action)
    angular_integral = float(
        np.dot(weights, molecular_orientation * onsager_action)
    )
    p2_integral = float(
        np.dot(weights, molecular_orientation * p2_action)
    )

    stacking_term = beta_value * stacking * aggregate_density
    ideal_term = float(
        np.dot(
            weights,
            aggregate_orientation * (np.log(population.amplitude) - 1.0)
            + molecular_orientation * population.log_ratios,
        )
    )
    independent_hard = float(
        np.pi * diameter**2 * aggregate_density * density
        + (2.0 * np.pi * diameter**3 / 3.0) * aggregate_density**2
    )
    angular_hard = float(diameter * angular_integral)
    hard = independent_hard + angular_hard
    meanfield = float(-0.5 * strength * p2_integral)
    free_energy = float(stacking_term + ideal_term + hard + meanfield)

    amplitude_residual = float(
        np.log(population.amplitude)
        + beta_value * stacking
        + np.pi * diameter**2 * density
        + (4.0 * np.pi * diameter**3 / 3.0) * aggregate_density
    )
    local_lambdas = (
        -population.log_ratios
        - np.pi * diameter**2 * aggregate_density
        - 2.0 * diameter * onsager_action
        + strength * p2_action
    )
    lambda_multiplier = float(
        np.dot(weights, molecular_orientation * local_lambdas) / density
    )
    field_residuals = local_lambdas - lambda_multiplier
    max_field_residual = float(np.max(np.abs(field_residuals)))
    max_stationarity = max(abs(amplitude_residual), max_field_residual)
    virial_pressure = float(aggregate_density + hard + meanfield)
    beta_mu = -lambda_multiplier
    legendre_pressure = float(beta_mu * density - free_energy)
    pressure_error = float(legendre_pressure - virial_pressure)
    return Chapter6SphericalAnnealedState(
        population=population,
        beta=beta_value,
        stacking_energy=stacking,
        rod_diameter=diameter,
        maier_saupe_strength=strength,
        onsager_action=onsager_action,
        p2_action=p2_action,
        total_orientation_tensor=raw_tensor / density,
        angular_pair_average=angular_integral / density**2,
        p2_pair_average=p2_integral / density**2,
        stacking_free_energy_density=float(stacking_term),
        ideal_free_energy_density=ideal_term,
        orientation_independent_hard_free_energy_density=independent_hard,
        angular_hard_free_energy_density=angular_hard,
        hard_free_energy_density=hard,
        maier_saupe_free_energy_density=meanfield,
        free_energy_density=free_energy,
        amplitude_residual=amplitude_residual,
        local_lambda_multipliers=local_lambdas,
        lambda_multiplier=lambda_multiplier,
        beta_monomer_chemical_potential=beta_mu,
        field_residuals=field_residuals,
        max_field_residual=max_field_residual,
        max_stationarity_residual=max_stationarity,
        virial_osmotic_pressure=virial_pressure,
        legendre_osmotic_pressure=legendre_pressure,
        pressure_identity_error=pressure_error,
    )


def evaluate_chapter6_spherical_annealed_isotropic_state(
    quadrature: Chapter6SphereQuadrature,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    maier_saupe_strength: float = 0.0,
    kernel_block_size: int = 128,
) -> Chapter6SphericalAnnealedState:
    """Evaluate the analytic isotropic mass-action state at fixed density."""

    density = _positive(molecular_density, "molecular_density")
    beta_value = _positive(beta, "beta")
    diameter = _positive(rod_diameter, "rod_diameter")
    stacking = float(stacking_energy)
    if not np.isfinite(stacking):
        raise ValueError("stacking_energy must be finite")

    def residual(log_ratio: float) -> float:
        ratio = float(np.exp(log_ratio))
        aggregate_density = density * (1.0 - ratio)
        log_amplitude = (
            np.log(density)
            + 2.0 * np.log(-np.expm1(log_ratio))
            - log_ratio
        )
        return float(
            log_amplitude
            + beta_value * stacking
            + np.pi * diameter**2 * density
            + (4.0 * np.pi * diameter**3 / 3.0) * aggregate_density
        )

    lower = -80.0
    upper = -1e-14
    if residual(lower) <= 0.0 or residual(upper) >= 0.0:
        raise RuntimeError("could not bracket isotropic annealed ratio")
    for _ in range(200):
        midpoint = 0.5 * (lower + upper)
        value = residual(midpoint)
        if value > 0.0:
            lower = midpoint
        else:
            upper = midpoint
        if upper - lower < 2e-14:
            break
    log_ratio = 0.5 * (lower + upper)
    return evaluate_chapter6_spherical_annealed_state(
        quadrature=quadrature,
        molecular_density=density,
        log_ratios=np.full(len(quadrature.weights), log_ratio),
        beta=beta_value,
        stacking_energy=stacking,
        rod_diameter=diameter,
        maier_saupe_strength=maier_saupe_strength,
        kernel_block_size=kernel_block_size,
    )


def _solve_annealed_amplitude_shift(
    quadrature: Chapter6SphereQuadrature,
    molecular_density: float,
    shape: np.ndarray,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
) -> np.ndarray:
    """Solve the additive log-ratio shift that closes aggregate mass action."""

    density = float(molecular_density)
    diameter = float(rod_diameter)
    upper = -float(np.max(shape)) - 1e-12

    def evaluate(shift: float) -> tuple[float, np.ndarray]:
        logs = shift + shape
        population = evaluate_chapter6_spherical_annealed_population(
            quadrature,
            density,
            logs,
        )
        residual = (
            np.log(population.amplitude)
            + beta * stacking_energy
            + np.pi * diameter**2 * density
            + (4.0 * np.pi * diameter**3 / 3.0)
            * population.aggregate_density
        )
        return float(residual), logs

    upper_value, _ = evaluate(upper)
    if upper_value >= 0.0:
        raise ValueError("could not reach the normalizable amplitude branch")
    lower = upper - 80.0
    lower_value, _ = evaluate(lower)
    for _ in range(20):
        if lower_value > 0.0:
            break
        lower -= 80.0
        lower_value, _ = evaluate(lower)
    if lower_value <= 0.0:
        raise ValueError("could not bracket the annealed amplitude shift")
    for _ in range(200):
        midpoint = 0.5 * (lower + upper)
        value, _ = evaluate(midpoint)
        if value > 0.0:
            lower = midpoint
        else:
            upper = midpoint
        if upper - lower < 2e-13:
            break
    return 0.5 * (lower + upper) + shape


def solve_chapter6_spherical_annealed_phase(
    quadrature: Chapter6SphereQuadrature,
    molecular_density: float,
    initial_log_ratios: np.ndarray,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    maier_saupe_strength: float = 0.0,
    tolerance: float = 1e-9,
    max_iterations: int = 300,
    initial_mix: float = 0.2,
    minimum_mix: float = 1e-9,
    kernel_block_size: int = 128,
) -> Chapter6SphericalAnnealedRoot:
    """Solve the exact-infinite fixed-density Euler equations in log-ratio space."""

    tolerance_value = _positive(tolerance, "tolerance")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations,
        (int, np.integer),
    ):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    mix = float(initial_mix)
    minimum = float(minimum_mix)
    if not np.isfinite(mix) or not 0.0 < mix <= 1.0:
        raise ValueError("initial_mix must be finite and in (0, 1]")
    if not np.isfinite(minimum) or not 0.0 < minimum <= mix:
        raise ValueError("minimum_mix must be finite and in (0, initial_mix]")

    arguments = dict(
        quadrature=quadrature,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        rod_diameter=rod_diameter,
        maier_saupe_strength=maier_saupe_strength,
        kernel_block_size=kernel_block_size,
    )
    state = evaluate_chapter6_spherical_annealed_state(
        log_ratios=initial_log_ratios,
        **arguments,
    )
    free_energy_history = [state.free_energy_density]
    stationarity_history = [state.max_stationarity_residual]
    accepted_mix_history: list[float] = []

    def is_stationary(candidate: Chapter6SphericalAnnealedState) -> bool:
        return bool(
            candidate.max_stationarity_residual <= tolerance_value
            and abs(candidate.pressure_identity_error)
            <= max(1e-10, 10.0 * tolerance_value)
            and candidate.population.tail_gap > 0.0
        )

    for _ in range(int(max_iterations)):
        if is_stationary(state):
            return Chapter6SphericalAnnealedRoot(
                state=state,
                free_energy_history=tuple(free_energy_history),
                stationarity_history=tuple(stationarity_history),
                accepted_mix_history=tuple(accepted_mix_history),
                iterations=len(accepted_mix_history),
                stationary=True,
                status="stationary",
            )
        shape = _apolarized(
            quadrature,
            -2.0 * state.rod_diameter * state.onsager_action
            + state.maier_saupe_strength * state.p2_action,
        )
        target = _solve_annealed_amplitude_shift(
            quadrature=quadrature,
            molecular_density=state.population.molecular_density,
            shape=shape,
            beta=state.beta,
            stacking_energy=state.stacking_energy,
            rod_diameter=state.rod_diameter,
        )
        current_logs = state.population.log_ratios
        trial_mix = mix
        accepted = None
        energy_tolerance = 64.0 * np.finfo(float).eps * max(
            1.0,
            abs(state.free_energy_density),
        )
        while trial_mix >= minimum:
            trial_logs = (
                (1.0 - trial_mix) * current_logs + trial_mix * target
            )
            trial_logs = _apolarized(quadrature, trial_logs)
            candidate = evaluate_chapter6_spherical_annealed_state(
                log_ratios=trial_logs,
                **arguments,
            )
            if candidate.free_energy_density <= (
                state.free_energy_density + energy_tolerance
            ):
                accepted = candidate
                break
            trial_mix *= 0.5
        if accepted is None:
            return Chapter6SphericalAnnealedRoot(
                state=state,
                free_energy_history=tuple(free_energy_history),
                stationarity_history=tuple(stationarity_history),
                accepted_mix_history=tuple(accepted_mix_history),
                iterations=len(accepted_mix_history),
                stationary=False,
                status="free_energy_backtracking_failed",
            )
        state = accepted
        accepted_mix_history.append(float(trial_mix))
        free_energy_history.append(state.free_energy_density)
        stationarity_history.append(state.max_stationarity_residual)

    return Chapter6SphericalAnnealedRoot(
        state=state,
        free_energy_history=tuple(free_energy_history),
        stationarity_history=tuple(stationarity_history),
        accepted_mix_history=tuple(accepted_mix_history),
        iterations=len(accepted_mix_history),
        stationary=False,
        status="maximum_iterations_reached",
    )

"""Exact-length full-sphere annealed WLC closure with explicit solvent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCBasis,
    Chapter6SphericalWLCPhaseResidual,
    Chapter6SphericalWLCPhaseState,
    chapter6_spherical_wlc_geometry,
    evaluate_chapter6_spherical_wlc_phase_residual,
    evaluate_chapter6_spherical_wlc_propagator,
)


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventGeometry:
    """Second-virial coefficients for contour units and spherical solvent."""

    length_unit: float
    rod_diameter: float
    solvent_diameter: float
    aggregate_molecular_coefficient: float
    aggregate_aggregate_coefficient: float
    angular_excluded_scale: float
    solvent_molecular_coefficient: float
    solvent_aggregate_coefficient: float
    solvent_pair_coefficient: float


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventState:
    """Semi-grand thermodynamic ledger after both scalar eliminations."""

    base_state: Chapter6SphericalWLCPhaseState
    geometry: Chapter6SphericalWLCSolventGeometry
    solvent_reservoir_chemical_potential: float
    solvent_density: float
    solvent_chemical_potential: float
    physical_lambda: float
    solvent_ideal_free_energy_density: float
    rod_solvent_free_energy_density: float
    solvent_pair_free_energy_density: float
    free_energy_density: float
    semi_grand_free_energy_density: float
    virial_osmotic_pressure: float
    legendre_osmotic_pressure: float
    pressure_identity_error: float

    @property
    def basis(self):
        return self.base_state.basis

    @property
    def propagator(self):
        return self.base_state.propagator

    @property
    def population(self):
        return self.base_state.population

    @property
    def field_coefficients(self):
        return self.base_state.field_coefficients

    @property
    def segment_harmonic_coefficients(self):
        return self.base_state.segment_harmonic_coefficients

    @property
    def second_rank_order_norm(self):
        return self.base_state.second_rank_order_norm

    @property
    def target_molecular_density(self):
        return self.base_state.target_molecular_density

    @property
    def lambda_effective(self):
        return self.base_state.lambda_effective


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventPhaseResidual:
    """Solvent, activity, and all nonconstant harmonic Euler residuals."""

    state: Chapter6SphericalWLCSolventState
    activity_residual: float
    solvent_residual: float
    field_residuals: np.ndarray
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventReducedState:
    """Fixed-density state after nested solvent and activity elimination."""

    result: Chapter6SphericalWLCSolventPhaseResidual
    lower_lambda: float
    upper_lambda: float
    solvent_log_density_bracket: tuple[float, float]
    activity_iterations: int
    solvent_iterations: int
    scalar_closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventPhaseRoot:
    """Damped-Newton stationary root after nested scalar elimination."""

    result: Chapter6SphericalWLCSolventPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    stationary: bool
    status: str


def _positive(value: float, name: str) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return converted


def _nonnegative(value: float, name: str) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return converted


def chapter6_spherical_wlc_solvent_geometry(
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
) -> Chapter6SphericalWLCSolventGeometry:
    """Return exact contour-unit rod/solvent second-virial coefficients."""

    unit = _positive(length_unit, "length_unit")
    diameter = _positive(rod_diameter, "rod_diameter")
    solvent = _nonnegative(solvent_diameter, "solvent_diameter")
    summed = diameter + solvent
    return Chapter6SphericalWLCSolventGeometry(
        length_unit=unit,
        rod_diameter=diameter,
        solvent_diameter=solvent,
        aggregate_molecular_coefficient=float(np.pi * diameter**2 * unit),
        aggregate_aggregate_coefficient=float(2.0 * np.pi * diameter**3 / 3.0),
        angular_excluded_scale=float(diameter * unit**2),
        solvent_molecular_coefficient=float(np.pi * summed**2 * unit / 4.0),
        solvent_aggregate_coefficient=float(np.pi * summed**3 / 6.0),
        solvent_pair_coefficient=float(2.0 * np.pi * solvent**3 / 3.0),
    )


def _base_geometry(geometry: Chapter6SphericalWLCSolventGeometry):
    base = chapter6_spherical_wlc_geometry(geometry.rod_diameter)
    return type(base)(
        aggregate_molecular_coefficient=(
            geometry.aggregate_molecular_coefficient
        ),
        aggregate_aggregate_coefficient=(
            geometry.aggregate_aggregate_coefficient
        ),
        angular_excluded_scale=geometry.angular_excluded_scale,
    )


def _solve_solvent_log_density(
    target: float,
    pair_coefficient: float,
    tolerance: float,
    max_iterations: int,
) -> tuple[float, tuple[float, float], int, float]:
    """Solve ``log(rho_s)+2 C_s rho_s=target`` monotonically."""

    upper = float(target)

    def residual(log_density: float) -> float:
        return float(log_density + 2.0 * pair_coefficient * np.exp(log_density) - target)

    lower = upper - 1.0
    for _ in range(80):
        if residual(lower) < 0.0:
            break
        lower -= max(1.0, abs(lower - upper))
    else:
        raise ValueError("could not bracket the solvent density root")
    initial = (float(lower), float(upper))
    current = 0.5 * (lower + upper)
    for iteration in range(1, max_iterations + 1):
        current = 0.5 * (lower + upper)
        value = residual(current)
        if abs(value) < tolerance:
            return current, initial, iteration, value
        if value > 0.0:
            upper = current
        else:
            lower = current
    return current, initial, max_iterations, residual(current)


def evaluate_chapter6_spherical_wlc_solvent_phase_residual(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    field_coefficients: np.ndarray,
    lambda_effective: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCSolventGeometry,
    persistence_length: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float = 0.0,
    solvent_tolerance: float = 1e-12,
    solvent_max_iterations: int = 180,
) -> Chapter6SphericalWLCSolventPhaseResidual:
    """Evaluate a trial state with solvent density eliminated exactly."""

    mu_reservoir = float(solvent_reservoir_chemical_potential)
    if not np.isfinite(mu_reservoir):
        raise ValueError("solvent_reservoir_chemical_potential must be finite")
    tolerance = _positive(solvent_tolerance, "solvent_tolerance")
    if isinstance(solvent_max_iterations, (bool, np.bool_)) or not isinstance(
        solvent_max_iterations, (int, np.integer)
    ):
        raise TypeError("solvent_max_iterations must be an integer")
    if solvent_max_iterations < 1:
        raise ValueError("solvent_max_iterations must be positive")
    base = evaluate_chapter6_spherical_wlc_phase_residual(
        basis=basis,
        molecular_density=molecular_density,
        field_coefficients=field_coefficients,
        lambda_effective=lambda_effective,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=_base_geometry(geometry),
        persistence_length=persistence_length,
        maier_saupe_strength=maier_saupe_strength,
    )
    molecular = base.state.target_molecular_density
    aggregate = base.state.population.aggregate_density
    target = (
        mu_reservoir
        - geometry.solvent_molecular_coefficient * molecular
        - geometry.solvent_aggregate_coefficient * aggregate
    )
    log_solvent, _, _, _ = _solve_solvent_log_density(
        target,
        geometry.solvent_pair_coefficient,
        tolerance,
        int(solvent_max_iterations),
    )
    solvent_density = float(np.exp(log_solvent))
    solvent_mu = float(
        log_solvent
        + geometry.solvent_molecular_coefficient * molecular
        + geometry.solvent_aggregate_coefficient * aggregate
        + 2.0 * geometry.solvent_pair_coefficient * solvent_density
    )
    solvent_residual = float(solvent_mu - mu_reservoir)
    activity_residual = float(
        base.activity_residual
        + geometry.solvent_aggregate_coefficient * solvent_density
    )
    solvent_ideal = float(solvent_density * (log_solvent - 1.0))
    rod_solvent = float(
        solvent_density
        * (
            geometry.solvent_molecular_coefficient * molecular
            + geometry.solvent_aggregate_coefficient * aggregate
        )
    )
    solvent_pair = float(
        geometry.solvent_pair_coefficient * solvent_density**2
    )
    free_energy = float(
        base.state.free_energy_density
        + solvent_ideal
        + rod_solvent
        + solvent_pair
    )
    semi_grand = float(free_energy - mu_reservoir * solvent_density)
    physical_lambda = float(
        base.state.physical_lambda
        - geometry.solvent_molecular_coefficient * solvent_density
    )
    virial_pressure = float(
        base.state.population.aggregate_density
        + base.state.hard_free_energy_density
        + base.state.maier_saupe_free_energy_density
        + solvent_density
        + rod_solvent
        + solvent_pair
    )
    legendre_pressure = float(-semi_grand - physical_lambda * molecular)
    state = Chapter6SphericalWLCSolventState(
        base_state=base.state,
        geometry=geometry,
        solvent_reservoir_chemical_potential=mu_reservoir,
        solvent_density=solvent_density,
        solvent_chemical_potential=solvent_mu,
        physical_lambda=physical_lambda,
        solvent_ideal_free_energy_density=solvent_ideal,
        rod_solvent_free_energy_density=rod_solvent,
        solvent_pair_free_energy_density=solvent_pair,
        free_energy_density=free_energy,
        semi_grand_free_energy_density=semi_grand,
        virial_osmotic_pressure=virial_pressure,
        legendre_osmotic_pressure=legendre_pressure,
        pressure_identity_error=float(legendre_pressure - virial_pressure),
    )
    residual_vector = np.concatenate(
        [base.field_residuals, [activity_residual, solvent_residual]]
    )
    return Chapter6SphericalWLCSolventPhaseResidual(
        state=state,
        activity_residual=activity_residual,
        solvent_residual=solvent_residual,
        field_residuals=base.field_residuals.copy(),
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def evaluate_chapter6_spherical_wlc_solvent_reduced_state(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    field_coefficients: np.ndarray,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCSolventGeometry,
    persistence_length: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float = 0.0,
    scalar_tolerance: float = 1e-11,
    max_iterations: int = 180,
) -> Chapter6SphericalWLCSolventReducedState:
    """Eliminate solvent density and aggregate activity at fixed field."""

    tolerance = _positive(scalar_tolerance, "scalar_tolerance")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations, (int, np.integer)
    ):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    field = np.asarray(field_coefficients, dtype=float)
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=field,
        persistence_length=persistence_length,
    )

    def evaluate(multiplier: float):
        return evaluate_chapter6_spherical_wlc_solvent_phase_residual(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=field,
            lambda_effective=multiplier,
            beta=beta,
            stacking_energy=stacking_energy,
            geometry=geometry,
            persistence_length=persistence_length,
            solvent_reservoir_chemical_potential=(
                solvent_reservoir_chemical_potential
            ),
            maier_saupe_strength=maier_saupe_strength,
            solvent_tolerance=min(0.1 * tolerance, 1e-13),
            solvent_max_iterations=max_iterations,
        )

    gap = 1e-6
    lower_state = None
    for _ in range(14):
        lower = propagator.dominant_eigenvalue + gap
        try:
            candidate = evaluate(lower)
        except ValueError:
            gap *= 10.0
            continue
        if candidate.activity_residual < 0.0:
            lower_state = candidate
            break
        gap *= 0.1
    if lower_state is None:
        raise ValueError("could not bracket activity above the spectral tail")
    upper = propagator.dominant_eigenvalue + max(1.0, 2.0 * gap)
    upper_state = evaluate(upper)
    expansion = 1.0
    for _ in range(80):
        if upper_state.activity_residual > 0.0:
            break
        expansion *= 2.0
        upper = propagator.dominant_eigenvalue + expansion
        upper_state = evaluate(upper)
    else:
        raise ValueError("could not bracket the aggregate activity root")
    initial_lower = float(lower)
    initial_upper = float(upper)
    current = lower_state
    for iteration in range(1, int(max_iterations) + 1):
        midpoint = 0.5 * (lower + upper)
        current = evaluate(midpoint)
        if abs(current.activity_residual) < tolerance:
            break
        if current.activity_residual > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    target = (
        float(solvent_reservoir_chemical_potential)
        - geometry.solvent_molecular_coefficient * float(molecular_density)
        - geometry.solvent_aggregate_coefficient
        * current.state.population.aggregate_density
    )
    _, solvent_bracket, solvent_iterations, _ = _solve_solvent_log_density(
        target,
        geometry.solvent_pair_coefficient,
        min(0.1 * tolerance, 1e-13),
        int(max_iterations),
    )
    closed = bool(
        abs(current.activity_residual) < tolerance
        and abs(current.solvent_residual) < tolerance
    )
    return Chapter6SphericalWLCSolventReducedState(
        result=current,
        lower_lambda=initial_lower,
        upper_lambda=initial_upper,
        solvent_log_density_bracket=solvent_bracket,
        activity_iterations=iteration,
        solvent_iterations=solvent_iterations,
        scalar_closed=closed,
        status=(
            "spherical_wlc_solvent_scalars_eliminated"
            if closed
            else "spherical_wlc_solvent_scalars_not_closed"
        ),
    )


def evaluate_chapter6_spherical_wlc_solvent_isotropic_state(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCSolventGeometry,
    persistence_length: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float = 0.0,
    scalar_tolerance: float = 1e-11,
) -> Chapter6SphericalWLCSolventPhaseResidual:
    """Return the scalar-closed analytic-symmetry isotropic state."""

    reduced = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
        basis=basis,
        molecular_density=molecular_density,
        field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=geometry,
        persistence_length=persistence_length,
        solvent_reservoir_chemical_potential=(
            solvent_reservoir_chemical_potential
        ),
        maier_saupe_strength=maier_saupe_strength,
        scalar_tolerance=scalar_tolerance,
    )
    return reduced.result


def solve_chapter6_spherical_wlc_solvent_phase(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    initial_field_coefficients: np.ndarray,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCSolventGeometry,
    persistence_length: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float = 0.0,
    tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    require_ordered: bool = True,
) -> Chapter6SphericalWLCSolventPhaseRoot:
    """Solve only nonconstant harmonic fields at fixed reservoir and mass."""

    tolerance_value = _positive(tolerance, "tolerance")
    difference_step = _positive(
        finite_difference_step, "finite_difference_step"
    )
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations, (int, np.integer)
    ):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    field = np.asarray(initial_field_coefficients, dtype=float)
    expected = len(basis.mode_degrees) - 1
    if field.shape != (expected,) or np.any(~np.isfinite(field)):
        raise ValueError(
            "initial_field_coefficients must contain every finite mode"
        )
    field = field.copy()

    def evaluate(candidate: np.ndarray):
        return evaluate_chapter6_spherical_wlc_solvent_reduced_state(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=candidate,
            beta=beta,
            stacking_energy=stacking_energy,
            geometry=geometry,
            persistence_length=persistence_length,
            solvent_reservoir_chemical_potential=(
                solvent_reservoir_chemical_potential
            ),
            maier_saupe_strength=maier_saupe_strength,
            scalar_tolerance=min(0.05 * tolerance_value, 1e-11),
        ).result

    current = evaluate(field)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(int(max_iterations)):
        if current.max_abs_residual < tolerance_value:
            break
        base = current.field_residuals
        jacobian = np.empty((expected, expected), dtype=float)
        for index in range(expected):
            step = difference_step * max(1.0, abs(field[index]))
            plus_field = field.copy()
            minus_field = field.copy()
            plus_field[index] += step
            minus_field[index] -= step
            try:
                plus = evaluate(plus_field).field_residuals
                minus = evaluate(minus_field).field_residuals
                jacobian[:, index] = (plus - minus) / (2.0 * step)
            except ValueError:
                plus = evaluate(plus_field).field_residuals
                jacobian[:, index] = (plus - base) / step
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        if np.any(~np.isfinite(delta)):
            break
        accepted = False
        damping = 1.0
        for _ in range(28):
            candidate_field = field + damping * delta
            try:
                candidate = evaluate(candidate_field)
            except ValueError:
                damping *= 0.5
                continue
            if candidate.max_abs_residual < current.max_abs_residual:
                field = candidate_field
                current = candidate
                accepted = True
                break
            damping *= 0.5
        step_history.append(float(damping * np.linalg.norm(delta)))
        residual_history.append(current.max_abs_residual)
        if not accepted:
            break
    residual_closed = current.max_abs_residual < tolerance_value
    pressure_closed = abs(current.state.pressure_identity_error) <= max(
        1e-8, 10.0 * tolerance_value
    )
    ordered = current.state.second_rank_order_norm > 1e-4
    stationary = bool(
        residual_closed
        and pressure_closed
        and current.state.population.tail_exponent < 0.0
        and (ordered or not require_ordered)
    )
    if stationary:
        status = "spherical_wlc_solvent_phase_stationary"
    elif residual_closed and require_ordered and not ordered:
        status = "spherical_wlc_solvent_ordered_branch_lost"
    elif residual_closed and not pressure_closed:
        status = "spherical_wlc_solvent_pressure_identity_not_closed"
    else:
        status = "spherical_wlc_solvent_phase_not_converged"
    return Chapter6SphericalWLCSolventPhaseRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        stationary=stationary,
        status=status,
    )

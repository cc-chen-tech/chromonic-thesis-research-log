"""Exact-length full-sphere annealed WLC closure with explicit solvent."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCBasis,
    Chapter6SphericalWLCPhaseResidual,
    Chapter6SphericalWLCPhaseState,
    _readonly,
    _readonly_integer,
    _spherical_wlc_degree_norms,
    _spherical_wlc_seed_fields,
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
    scalar_root_count: int
    selected_scalar_slope: float
    multiple_scalar_roots: bool
    scalar_root_scan_certified: bool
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


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventReducedHessian:
    """Fixed-density semi-grand Hessian after both scalar eliminations."""

    source: Chapter6SphericalWLCSolventPhaseResidual
    perturbation_size: float
    segment_response: np.ndarray
    residual_jacobian: np.ndarray
    raw_hessian: np.ndarray
    reduced_hessian: np.ndarray
    eigenvalues: np.ndarray
    symmetry_error: float
    symmetry_tolerance: float
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventAxisymmetricStability:
    """Signed-m solvent stability after analytic rotation projection."""

    reduced_hessian: Chapter6SphericalWLCSolventReducedHessian
    signed_orders: tuple[int, ...]
    block_indices: tuple[np.ndarray, ...]
    block_eigenvalues: tuple[np.ndarray, ...]
    block_minimum_curvatures: np.ndarray
    cross_block_max_abs: float
    paired_block_spectrum_error: float
    block_union_spectrum_error: float
    goldstone_curvatures: np.ndarray
    goldstone_tangents: np.ndarray
    goldstone_residuals: np.ndarray
    goldstone_subspace_overlap: float
    minimum_nongoldstone_curvature: float
    nonaxisymmetric_field_norm: float
    axisymmetry_tolerance: float
    block_tolerance: float
    goldstone_tolerance: float
    curvature_tolerance: float
    locally_stable: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventCompetition:
    """Stationary roots and complete solvent-eliminated stability spectra."""

    roots: tuple[Chapter6SphericalWLCSolventPhaseRoot, ...]
    stationary_indices: tuple[int, ...]
    distinct_stationary_indices: tuple[int, ...]
    degree_norms: np.ndarray
    invariant_signatures: np.ndarray
    reduced_hessians: np.ndarray
    reduced_hessian_eigenvalues: np.ndarray
    reduced_hessian_symmetry_errors: np.ndarray
    minimum_tested_curvatures: np.ndarray
    curvature_tolerance: float
    preferred_index: int
    preferred_root: Chapter6SphericalWLCSolventPhaseRoot
    sampled_preferred: bool
    tested_local_minimum: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventCoexistenceResidual:
    isotropic: Chapter6SphericalWLCSolventPhaseResidual
    nematic: Chapter6SphericalWLCSolventPhaseRoot
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    nematic_order_parameter: float
    tails_normalizable: bool
    sampled_preferred: bool
    tested_local_minimum: bool


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventBranchPoint:
    requested_nematic_molecular_density: float
    competition: Chapter6SphericalWLCSolventCompetition | None
    nematic: Chapter6SphericalWLCSolventPhaseRoot | None
    isotropic: Chapter6SphericalWLCSolventPhaseResidual | None
    residual: Chapter6SphericalWLCSolventCoexistenceResidual | None
    valid: bool
    status: str
    branch_signature: np.ndarray | None = None
    branch_signature_step: float = float("nan")


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventBracketScan:
    points: tuple[Chapter6SphericalWLCSolventBranchPoint, ...]
    valid_points: tuple[Chapter6SphericalWLCSolventBranchPoint, ...]
    pressure_sign_change_indices: tuple[tuple[int, int], ...]
    pressure_bracket_found: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventCoexistenceRoot:
    result: Chapter6SphericalWLCSolventCoexistenceResidual
    pressure_residual_history: tuple[float, ...]
    nematic_density_bracket_history: tuple[tuple[float, float], ...]
    branch_signature_step_history: tuple[float, ...]
    max_branch_signature_step: float
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventFractionation:
    lengths: np.ndarray
    isotropic_number_densities: np.ndarray
    nematic_number_densities: np.ndarray
    enrichment_ratios: np.ndarray
    first_enriched_length: int | None
    mean_length_ratio: float
    tail_enrichment_exponent: float
    isotropic_aggregate_reconstruction_error: float
    nematic_aggregate_reconstruction_error: float
    isotropic_molecular_reconstruction_error: float
    nematic_molecular_reconstruction_error: float


@dataclass(frozen=True)
class Chapter6SphericalWLCSolventParent:
    parent_molecular_density: float
    parent_solvent_density: float
    isotropic_volume_fraction: float
    nematic_volume_fraction: float
    reconstructed_parent_molecular_density: float
    reconstructed_parent_solvent_density: float
    molecular_reconstruction_error: float
    solvent_reconstruction_error: float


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
    solvent_bound_log, _, _, _ = _solve_solvent_log_density(
        float(solvent_reservoir_chemical_potential)
        - geometry.solvent_molecular_coefficient * float(molecular_density),
        geometry.solvent_pair_coefficient,
        min(0.1 * tolerance, 1e-13),
        int(max_iterations),
    )
    solvent_bound = float(np.exp(solvent_bound_log))
    scalar_monotone = bool(
        2.0 * geometry.aggregate_aggregate_coefficient
        - geometry.solvent_aggregate_coefficient**2
        * solvent_bound
        / (
            1.0
            + 2.0
            * geometry.solvent_pair_coefficient
            * solvent_bound
        )
        >= 0.0
    )
    upper = propagator.dominant_eigenvalue + max(1.0, 2.0 * gap)
    upper_state = evaluate(upper)
    expansion = max(1.0, 2.0 * gap)
    for _ in range(80):
        if upper_state.activity_residual > 0.0:
            break
        expansion *= 2.0
        upper = propagator.dominant_eigenvalue + expansion
        upper_state = evaluate(upper)
    else:
        raise ValueError("could not bracket the aggregate activity root")
    initial_lower = float(lower)
    if not scalar_monotone:
        # The solvent-eliminated activity residual can be reentrant when the
        # rod-solvent constant term overwhelms aggregate-aggregate repulsion.
        # Scan to a large asymptotic multiplier and retain resolved crossings.
        expansion = max(expansion, 1.0)
        while expansion < 512.0:
            expansion *= 2.0
        upper = propagator.dominant_eigenvalue + expansion
        upper_state = evaluate(upper)
        if upper_state.activity_residual <= 0.0:
            raise ValueError("aggregate activity was not positive asymptotically")
    initial_upper = float(upper)

    def bisect_activity(left: float, right: float):
        left_state = evaluate(left)
        right_state = evaluate(right)
        if left_state.activity_residual * right_state.activity_residual > 0.0:
            raise ValueError("activity bracket must contain a sign change")
        current_state = left_state
        used = 0
        for used in range(1, int(max_iterations) + 1):
            midpoint = 0.5 * (left + right)
            current_state = evaluate(midpoint)
            if abs(current_state.activity_residual) < tolerance:
                break
            if (
                left_state.activity_residual
                * current_state.activity_residual
                <= 0.0
            ):
                right = midpoint
                right_state = current_state
            else:
                left = midpoint
                left_state = current_state
        distance_to_tail = (
            current_state.state.lambda_effective
            - propagator.dominant_eigenvalue
        )
        step = min(
            1e-5 * max(1.0, abs(current_state.state.lambda_effective)),
            0.25 * distance_to_tail,
        )
        plus = evaluate(current_state.state.lambda_effective + step)
        minus = evaluate(current_state.state.lambda_effective - step)
        slope = float(
            (plus.activity_residual - minus.activity_residual) / (2.0 * step)
        )
        return current_state, used, slope

    if scalar_monotone:
        candidates = [bisect_activity(initial_lower, initial_upper)]
    else:
        lower_gap = initial_lower - propagator.dominant_eigenvalue
        upper_gap = initial_upper - propagator.dominant_eigenvalue
        ratios = np.linspace(
            np.exp(-lower_gap),
            np.exp(-upper_gap),
            32769,
        )
        multipliers = propagator.dominant_eigenvalue - np.log(ratios)
        sampled = [evaluate(float(value)) for value in multipliers]
        brackets = [
            (float(multipliers[index]), float(multipliers[index + 1]))
            for index in range(len(multipliers) - 1)
            if sampled[index].activity_residual
            * sampled[index + 1].activity_residual
            <= 0.0
        ]
        candidates = [bisect_activity(*bracket) for bracket in brackets]
    stable = [candidate for candidate in candidates if candidate[2] > 0.0]
    if not stable:
        raise ValueError("no scalar-stable aggregate activity root was found")
    current, iteration, selected_slope = min(
        stable,
        key=lambda candidate: candidate[0].state.semi_grand_free_energy_density,
    )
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
        scalar_root_count=len(candidates),
        selected_scalar_slope=selected_slope,
        multiple_scalar_roots=len(candidates) > 1,
        scalar_root_scan_certified=scalar_monotone,
        scalar_closed=closed,
        status=(
            "spherical_wlc_solvent_scalars_eliminated"
            if closed and scalar_monotone
            else "spherical_wlc_solvent_reentrant_roots_diagnostic"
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
    if not reduced.scalar_root_scan_certified:
        raise ValueError(
            "isotropic phase requires a globally certified scalar activity root"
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
        reduced = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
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
        )
        if not reduced.scalar_root_scan_certified:
            raise ValueError(
                "phase solve requires a globally certified scalar activity root"
            )
        return reduced.result

    current = evaluate(field)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    pressure_tolerance = max(1e-8, 10.0 * tolerance_value)
    for _ in range(int(max_iterations)):
        if (
            current.max_abs_residual < tolerance_value
            and abs(current.state.pressure_identity_error)
            <= pressure_tolerance
        ):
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
    pressure_closed = (
        abs(current.state.pressure_identity_error) <= pressure_tolerance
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


def _spherical_wlc_solvent_invariant_signature(
    basis: Chapter6SphericalWLCBasis,
    modes: np.ndarray,
) -> np.ndarray:
    """Rotation invariants retaining degree amplitudes and cubic couplings."""

    coefficients = np.asarray(modes, dtype=float)
    if coefficients.shape != basis.mode_degrees.shape:
        raise ValueError("modes must contain every spherical harmonic mode")
    degrees = tuple(range(2, basis.maximum_degree + 1, 2))
    norms = {
        degree: float(np.linalg.norm(coefficients[basis.mode_degrees == degree]))
        for degree in degrees
    }
    invariants = [norms[degree] for degree in degrees]
    for first, second, third in itertools.combinations_with_replacement(
        degrees, 3
    ):
        first_mask = basis.mode_degrees == first
        second_mask = basis.mode_degrees == second
        third_mask = basis.mode_degrees == third
        numerator = float(
            np.einsum(
                "cab,c,a,b->",
                basis.gaunt_tensors[
                    np.ix_(third_mask, first_mask, second_mask)
                ],
                coefficients[third_mask],
                coefficients[first_mask],
                coefficients[second_mask],
                optimize=True,
            )
        )
        scale = norms[first] * norms[second] * norms[third]
        invariants.append(numerator / scale if scale > 1e-14 else 0.0)
    return np.asarray(invariants, dtype=float)


def _spherical_wlc_solvent_branch_signature(
    basis: Chapter6SphericalWLCBasis,
    modes: np.ndarray,
) -> np.ndarray:
    """Complete fixed-frame signature used for conservative continuation."""

    coefficients = np.asarray(modes, dtype=float)
    if coefficients.shape != basis.mode_degrees.shape:
        raise ValueError("modes must contain every spherical harmonic mode")
    return coefficients[1:].copy()


def evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
    residual: Chapter6SphericalWLCSolventPhaseResidual,
    perturbation_size: float = 2e-4,
) -> Chapter6SphericalWLCSolventReducedHessian:
    """Evaluate the solvent-eliminated reduced Hessian at a stationary state."""

    if not isinstance(residual, Chapter6SphericalWLCSolventPhaseResidual):
        raise TypeError(
            "residual must be a Chapter6SphericalWLCSolventPhaseResidual"
        )
    perturbation = _positive(perturbation_size, "perturbation_size")
    if residual.max_abs_residual > 1e-7:
        raise ValueError("source must be stationary")
    state = residual.state
    if abs(state.pressure_identity_error) > 1e-7:
        raise ValueError("source pressure identity must be closed")
    if state.population.tail_exponent >= 0.0:
        raise ValueError("source aggregate tail must be normalizable")

    field = np.asarray(state.field_coefficients, dtype=float)
    field_count = len(field)
    segment_response = np.empty((field_count, field_count))
    residual_jacobian = np.empty((field_count, field_count))
    arguments = dict(
        basis=state.basis,
        molecular_density=state.target_molecular_density,
        beta=state.base_state.beta,
        stacking_energy=state.base_state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        solvent_reservoir_chemical_potential=(
            state.solvent_reservoir_chemical_potential
        ),
        maier_saupe_strength=state.base_state.maier_saupe_strength,
        scalar_tolerance=1e-11,
    )
    for column in range(field_count):
        direction = np.zeros(field_count)
        direction[column] = perturbation
        plus = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
            field_coefficients=field + direction,
            **arguments,
        )
        minus = evaluate_chapter6_spherical_wlc_solvent_reduced_state(
            field_coefficients=field - direction,
            **arguments,
        )
        if not plus.scalar_closed or not minus.scalar_closed:
            raise ValueError("perturbed solvent and activity roots did not close")
        if (
            not plus.scalar_root_scan_certified
            or not minus.scalar_root_scan_certified
        ):
            raise ValueError("perturbed scalar activity root is not certified")
        segment_response[:, column] = (
            plus.result.state.segment_harmonic_coefficients[1:]
            - minus.result.state.segment_harmonic_coefficients[1:]
        ) / (2.0 * perturbation)
        residual_jacobian[:, column] = (
            plus.result.field_residuals - minus.result.field_residuals
        ) / (2.0 * perturbation)

    raw_hessian = (
        -state.target_molecular_density
        * np.einsum(
            "ki,kj->ij",
            segment_response,
            residual_jacobian,
            optimize=False,
        )
    )
    symmetry_error = float(np.max(np.abs(raw_hessian - raw_hessian.T)))
    reduced_hessian = 0.5 * (raw_hessian + raw_hessian.T)
    eigenvalues = np.linalg.eigvalsh(reduced_hessian)
    symmetry_tolerance = float(
        max(
            2e-4,
            4096.0
            * np.finfo(float).eps
            * max(1, field_count**3)
            * max(1.0, float(np.linalg.norm(reduced_hessian, ord=2))),
        )
    )
    arrays = (
        segment_response,
        residual_jacobian,
        raw_hessian,
        reduced_hessian,
        eigenvalues,
    )
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("reduced solvent Hessian diagnostics must be finite")
    if symmetry_error > symmetry_tolerance:
        raise ValueError("reduced solvent Hessian symmetry did not close")
    return Chapter6SphericalWLCSolventReducedHessian(
        source=residual,
        perturbation_size=perturbation,
        segment_response=_readonly(segment_response),
        residual_jacobian=_readonly(residual_jacobian),
        raw_hessian=_readonly(raw_hessian),
        reduced_hessian=_readonly(reduced_hessian),
        eigenvalues=_readonly(eigenvalues),
        symmetry_error=symmetry_error,
        symmetry_tolerance=symmetry_tolerance,
        status="spherical_wlc_solvent_reduced_hessian_closed",
    )


def evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(
    residual: Chapter6SphericalWLCSolventPhaseResidual,
    perturbation_size: float = 2e-4,
    axisymmetry_tolerance: float = 1e-7,
    block_tolerance: float = 5e-4,
    goldstone_tolerance: float = 5e-4,
    curvature_tolerance: float = 2e-4,
) -> Chapter6SphericalWLCSolventAxisymmetricStability:
    """Classify every signed-m curvature block of an ordered solvent root."""

    if not isinstance(residual, Chapter6SphericalWLCSolventPhaseResidual):
        raise TypeError(
            "residual must be a Chapter6SphericalWLCSolventPhaseResidual"
        )
    tolerances = tuple(
        float(value)
        for value in (
            axisymmetry_tolerance,
            block_tolerance,
            goldstone_tolerance,
            curvature_tolerance,
        )
    )
    if any(not np.isfinite(value) for value in tolerances):
        raise ValueError("stability tolerances must be finite")
    if any(value <= 0.0 for value in tolerances[:3]) or tolerances[3] < 0.0:
        raise ValueError("stability tolerances must be positive or nonnegative")
    axis_limit, block_limit, goldstone_limit, curvature_limit = tolerances
    state = residual.state
    if state.second_rank_order_norm <= 1e-3:
        raise ValueError("source must be an ordered axisymmetric root")
    orders = np.asarray(state.basis.mode_orders[1:], dtype=int)
    degrees = np.asarray(state.basis.mode_degrees[1:], dtype=int)
    field = np.asarray(state.field_coefficients, dtype=float)
    nonaxisymmetric_norm = float(np.linalg.norm(field[orders != 0]))
    if nonaxisymmetric_norm > axis_limit:
        raise ValueError("source field must be axisymmetric in the current frame")

    certificate = evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
        residual,
        perturbation_size=perturbation_size,
    )
    hessian = np.asarray(certificate.reduced_hessian)
    signed_orders = tuple(int(value) for value in sorted(set(orders.tolist())))
    if -1 not in signed_orders or 1 not in signed_orders:
        raise ValueError("axisymmetric basis must resolve both rotational modes")
    indices = tuple(np.flatnonzero(orders == value) for value in signed_orders)
    block_spectra = tuple(
        np.linalg.eigvalsh(hessian[np.ix_(selected, selected)])
        for selected in indices
    )
    different_blocks = orders[:, None] != orders[None, :]
    cross_block = float(
        np.max(np.abs(hessian[different_blocks]))
        if np.any(different_blocks)
        else 0.0
    )

    spectrum_by_order = dict(zip(signed_orders, block_spectra))
    paired_errors = []
    for order in signed_orders:
        if order <= 0 or -order not in spectrum_by_order:
            continue
        positive = spectrum_by_order[order]
        negative = spectrum_by_order[-order]
        if positive.shape != negative.shape:
            raise ValueError("paired signed-m blocks must have equal dimensions")
        paired_errors.append(float(np.max(np.abs(positive - negative))))
    paired_error = max(paired_errors, default=0.0)
    union = np.sort(np.concatenate(block_spectra))
    union_error = float(np.max(np.abs(union - certificate.eigenvalues)))

    tangents = np.zeros((2, len(field)), dtype=float)
    for row, order in enumerate((-1, 1)):
        for degree in sorted(set(degrees[orders == order].tolist())):
            axial = np.flatnonzero((degrees == degree) & (orders == 0))
            rotated = np.flatnonzero((degrees == degree) & (orders == order))
            if len(axial) != 1 or len(rotated) != 1:
                raise ValueError("rotational Goldstone sectors are incomplete")
            tangents[row, rotated[0]] = (
                np.sqrt(0.5 * degree * (degree + 1.0)) * field[axial[0]]
            )
        norm = float(np.linalg.norm(tangents[row]))
        if norm <= 0.0:
            raise ValueError("rotational Goldstone tangent must be nonzero")
        tangents[row] /= norm

    tangent_images = np.einsum(
        "ai,ij->aj",
        tangents,
        hessian,
        optimize=False,
    )
    goldstone = np.einsum(
        "ai,ai->a",
        tangent_images,
        tangents,
        optimize=True,
    )
    goldstone_residuals = np.linalg.norm(
        tangent_images - goldstone[:, None] * tangents,
        axis=1,
    )
    _, full_eigenvectors = np.linalg.eigh(hessian)
    near_zero = full_eigenvectors[
        :,
        np.argsort(np.abs(certificate.eigenvalues))[:2],
    ]
    overlap = float(
        np.min(
            np.linalg.svd(
                np.einsum(
                    "ai,ij->aj",
                    tangents,
                    near_zero,
                    optimize=False,
                ),
                compute_uv=False,
            )
        )
    )
    tangent_basis, _ = np.linalg.qr(tangents.T, mode="complete")
    physical_basis = tangent_basis[:, 2:]
    if not physical_basis.shape[1]:
        raise ValueError("physical curvature sector is incomplete")
    physical_hessian = np.einsum(
        "ia,ij,jb->ab",
        physical_basis,
        hessian,
        physical_basis,
        optimize=False,
    )
    minimum_nongoldstone = float(np.min(np.linalg.eigvalsh(physical_hessian)))
    block_minima = np.array(
        [float(np.min(values)) for values in block_spectra],
        dtype=float,
    )
    diagnostics = (
        cross_block,
        paired_error,
        union_error,
        overlap,
        minimum_nongoldstone,
        nonaxisymmetric_norm,
        *goldstone,
        *goldstone_residuals,
        *block_minima,
    )
    if any(not np.isfinite(value) for value in diagnostics):
        raise ValueError("solvent axisymmetric stability diagnostics must be finite")
    locally_stable = bool(
        cross_block <= block_limit
        and paired_error <= block_limit
        and union_error <= block_limit
        and np.max(np.abs(goldstone)) <= goldstone_limit
        and np.max(goldstone_residuals) <= block_limit
        and overlap >= 1.0 - block_limit
        and minimum_nongoldstone >= -curvature_limit
    )
    return Chapter6SphericalWLCSolventAxisymmetricStability(
        reduced_hessian=certificate,
        signed_orders=signed_orders,
        block_indices=tuple(_readonly_integer(values) for values in indices),
        block_eigenvalues=tuple(_readonly(values) for values in block_spectra),
        block_minimum_curvatures=_readonly(block_minima),
        cross_block_max_abs=cross_block,
        paired_block_spectrum_error=paired_error,
        block_union_spectrum_error=union_error,
        goldstone_curvatures=_readonly(goldstone),
        goldstone_tangents=_readonly(tangents),
        goldstone_residuals=_readonly(goldstone_residuals),
        goldstone_subspace_overlap=overlap,
        minimum_nongoldstone_curvature=minimum_nongoldstone,
        nonaxisymmetric_field_norm=nonaxisymmetric_norm,
        axisymmetry_tolerance=axis_limit,
        block_tolerance=block_limit,
        goldstone_tolerance=goldstone_limit,
        curvature_tolerance=curvature_limit,
        locally_stable=locally_stable,
        status=(
            "spherical_wlc_solvent_axisymmetric_stability_closed"
            if locally_stable
            else "spherical_wlc_solvent_axisymmetric_stability_not_closed"
        ),
    )


def classify_chapter6_spherical_wlc_solvent_roots(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCSolventGeometry,
    persistence_length: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float = 0.0,
    seed_concentration: float = 6.0,
    continuation_field: np.ndarray | None = None,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 80,
    finite_difference_step: float = 1e-5,
    perturbation_size: float = 2e-4,
    curvature_tolerance: float = 2e-4,
) -> Chapter6SphericalWLCSolventCompetition:
    """Classify sampled roots using the complete reduced-field Hessian."""

    concentration = _positive(seed_concentration, "seed_concentration")
    perturbation = _positive(perturbation_size, "perturbation_size")
    curvature_limit = _nonnegative(
        curvature_tolerance, "curvature_tolerance"
    )
    seeds = _spherical_wlc_seed_fields(
        basis, concentration, continuation_field
    )
    common = dict(
        basis=basis,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=geometry,
        persistence_length=persistence_length,
        solvent_reservoir_chemical_potential=(
            solvent_reservoir_chemical_potential
        ),
        maier_saupe_strength=maier_saupe_strength,
    )
    roots = tuple(
        solve_chapter6_spherical_wlc_solvent_phase(
            initial_field_coefficients=seed,
            tolerance=phase_tolerance,
            max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            require_ordered=False,
            **common,
        )
        for seed in seeds
    )
    stationary_indices = tuple(
        index
        for index, root in enumerate(roots)
        if root.stationary
        and abs(root.result.state.pressure_identity_error) <= 1e-7
        and root.result.state.population.tail_exponent < 0.0
    )
    if not stationary_indices:
        raise ValueError("no stationary full-sphere WLC solvent root was found")
    degree_norms = np.array(
        [
            _spherical_wlc_degree_norms(
                basis, root.result.state.segment_harmonic_coefficients
            )
            for root in roots
        ]
    )
    invariant_signatures = np.array(
        [
            _spherical_wlc_solvent_invariant_signature(
                basis, root.result.state.segment_harmonic_coefficients
            )
            for root in roots
        ]
    )
    distinct: list[int] = []
    for index in stationary_indices:
        state = roots[index].result.state
        if not any(
            abs(
                state.semi_grand_free_energy_density
                - roots[previous].result.state.semi_grand_free_energy_density
            )
            < 1e-7
            and abs(
                state.population.tail_exponent
                - roots[previous].result.state.population.tail_exponent
            )
            < 1e-6
            and abs(
                state.solvent_density
                - roots[previous].result.state.solvent_density
            )
            < 1e-7
            and np.max(
                np.abs(
                    state.segment_harmonic_coefficients[1:]
                    - roots[previous]
                    .result.state.segment_harmonic_coefficients[1:]
                )
            )
            < 1e-5
            for previous in distinct
        ):
            distinct.append(index)

    field_count = len(basis.mode_degrees) - 1
    hessians = np.full((len(roots), field_count, field_count), np.nan)
    spectra = np.full((len(roots), field_count), np.nan)
    symmetry_errors = np.full(len(roots), np.nan)
    curvatures = np.full(len(roots), np.nan)

    for index in stationary_indices:
        certificate = evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(
            roots[index].result,
            perturbation_size=perturbation,
        )
        symmetry_errors[index] = certificate.symmetry_error
        hessians[index] = certificate.reduced_hessian
        spectra[index] = certificate.eigenvalues
        curvatures[index] = float(certificate.eigenvalues[0])

    preferred_index = min(
        stationary_indices,
        key=lambda index: roots[
            index
        ].result.state.semi_grand_free_energy_density,
    )
    tested_minimum = bool(curvatures[preferred_index] >= -curvature_limit)
    return Chapter6SphericalWLCSolventCompetition(
        roots=roots,
        stationary_indices=stationary_indices,
        distinct_stationary_indices=tuple(distinct),
        degree_norms=degree_norms,
        invariant_signatures=invariant_signatures,
        reduced_hessians=hessians,
        reduced_hessian_eigenvalues=spectra,
        reduced_hessian_symmetry_errors=symmetry_errors,
        minimum_tested_curvatures=curvatures,
        curvature_tolerance=curvature_limit,
        preferred_index=preferred_index,
        preferred_root=roots[preferred_index],
        sampled_preferred=True,
        tested_local_minimum=tested_minimum,
        status=(
            "sampled_preferred_spherical_wlc_solvent_root"
            if len(distinct) >= 2
            else "insufficient_distinct_spherical_wlc_solvent_roots"
        ),
    )


def evaluate_chapter6_spherical_wlc_solvent_coexistence_point(
    nematic: Chapter6SphericalWLCSolventPhaseRoot,
    competition: Chapter6SphericalWLCSolventCompetition | None = None,
    isotropic_density_tolerance: float = 1e-12,
    order_threshold: float = 1e-3,
) -> Chapter6SphericalWLCSolventCoexistenceResidual:
    """Pair an ordered root with its equal-physical-multiplier isotropic state."""

    tolerance = _positive(
        isotropic_density_tolerance, "isotropic_density_tolerance"
    )
    threshold = _positive(order_threshold, "order_threshold")
    if not nematic.stationary:
        raise ValueError("nematic root must be stationary")
    state = nematic.result.state
    if state.second_rank_order_norm <= threshold:
        raise ValueError("nematic root must retain nonzero second-rank order")
    sampled_preferred = False
    tested_minimum = False
    if competition is not None:
        matches = [
            index
            for index, root in enumerate(competition.roots)
            if root.stationary
            and np.allclose(
                root.result.state.field_coefficients,
                state.field_coefficients,
                rtol=0.0,
                atol=1e-7,
            )
        ]
        if not matches:
            raise ValueError("competition must classify the supplied nematic root")
        sampled_preferred = bool(
            abs(
                state.semi_grand_free_energy_density
                - competition.preferred_root.result.state.semi_grand_free_energy_density
            )
            <= 1e-7
        )
        tested_minimum = bool(
            all(
                competition.minimum_tested_curvatures[index]
                >= -competition.curvature_tolerance
                for index in matches
            )
        )
    base = state.base_state
    common = dict(
        basis=state.basis,
        beta=base.beta,
        stacking_energy=base.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        solvent_reservoir_chemical_potential=(
            state.solvent_reservoir_chemical_potential
        ),
        maier_saupe_strength=base.maier_saupe_strength,
    )
    target = state.physical_lambda
    upper_density = state.target_molecular_density

    def isotropic(density: float):
        return evaluate_chapter6_spherical_wlc_solvent_isotropic_state(
            molecular_density=density, **common
        )

    lower_density = max(1e-12, 1e-10 * upper_density)
    lower = isotropic(lower_density)
    upper = isotropic(upper_density)
    if not (
        lower.state.physical_lambda >= target
        and upper.state.physical_lambda <= target
    ):
        raise ValueError("isotropic physical multiplier was not bracketed")
    current = lower
    for _ in range(180):
        midpoint = 0.5 * (lower_density + upper_density)
        current = isotropic(midpoint)
        if current.state.physical_lambda > target:
            lower_density = midpoint
        else:
            upper_density = midpoint
        if (
            abs(current.state.physical_lambda - target) < 1e-12
            and upper_density - lower_density
            <= tolerance * max(1.0, upper_density)
        ):
            break
    current = isotropic(0.5 * (lower_density + upper_density))
    multiplier = float(current.state.physical_lambda - target)
    pressure = float(
        current.state.virial_osmotic_pressure
        - state.virial_osmotic_pressure
    )
    residual = np.array([multiplier, pressure])
    return Chapter6SphericalWLCSolventCoexistenceResidual(
        isotropic=current,
        nematic=nematic,
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        residual_vector=residual,
        max_abs_residual=float(np.max(np.abs(residual))),
        nematic_order_parameter=state.second_rank_order_norm,
        tails_normalizable=bool(
            current.state.population.tail_exponent < 0.0
            and state.population.tail_exponent < 0.0
        ),
        sampled_preferred=sampled_preferred,
        tested_local_minimum=tested_minimum,
    )


def _adjacent_solvent_pressure_changes(
    valid: np.ndarray, residuals: np.ndarray
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (index, index + 1)
        for index in range(len(valid) - 1)
        if valid[index]
        and valid[index + 1]
        and residuals[index] * residuals[index + 1] <= 0.0
    )


def _solvent_scan_status(
    valid_count: int,
    total_count: int,
    changes: tuple[tuple[int, int], ...],
) -> str:
    if changes:
        return "pressure_bracket_found_between_adjacent_stationary_samples"
    if valid_count < 2:
        return "insufficient_valid_stationary_samples"
    if valid_count < total_count:
        return "stationary_sample_sequence_interrupted"
    return "pressure_bracket_not_found_on_stationary_samples"


def scan_chapter6_spherical_wlc_solvent_bracket(
    basis: Chapter6SphericalWLCBasis,
    nematic_molecular_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCSolventGeometry,
    persistence_length: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float = 0.0,
    seed_concentration: float = 6.0,
    phase_tolerance: float = 2e-8,
    phase_max_iterations: int = 100,
    finite_difference_step: float = 1e-5,
    perturbation_size: float = 2e-4,
    curvature_tolerance: float = 2e-4,
    order_threshold: float = 1e-3,
    branch_signature_tolerance: float = 0.35,
) -> Chapter6SphericalWLCSolventBracketScan:
    """Scan a decreasing, unbroken ordered branch for adjacent pressure signs."""

    densities = np.asarray(nematic_molecular_densities, dtype=float)
    if (
        densities.ndim != 1
        or len(densities) < 2
        or np.any(~np.isfinite(densities))
        or np.any(densities <= 0.0)
        or np.any(np.diff(densities) >= 0.0)
    ):
        raise ValueError("nematic_molecular_densities must be strictly decreasing")
    signature_tolerance = _positive(
        branch_signature_tolerance, "branch_signature_tolerance"
    )
    points: list[Chapter6SphericalWLCSolventBranchPoint] = []
    continuation = None
    previous_signature = None
    for density in densities:
        try:
            competition = classify_chapter6_spherical_wlc_solvent_roots(
                basis=basis,
                molecular_density=float(density),
                beta=beta,
                stacking_energy=stacking_energy,
                geometry=geometry,
                persistence_length=persistence_length,
                solvent_reservoir_chemical_potential=(
                    solvent_reservoir_chemical_potential
                ),
                maier_saupe_strength=maier_saupe_strength,
                seed_concentration=seed_concentration,
                continuation_field=continuation,
                phase_tolerance=phase_tolerance,
                phase_max_iterations=phase_max_iterations,
                finite_difference_step=finite_difference_step,
                perturbation_size=perturbation_size,
                curvature_tolerance=curvature_tolerance,
            )
            index = competition.preferred_index if continuation is None else len(competition.roots) - 1
            nematic = competition.roots[index]
            state = nematic.result.state
            signature = _spherical_wlc_solvent_branch_signature(
                basis, state.segment_harmonic_coefficients
            )
            signature_step = 0.0 if previous_signature is None else float(
                np.linalg.norm(signature - previous_signature)
                / max(1.0, np.linalg.norm(previous_signature))
            )
            preferred = abs(
                state.semi_grand_free_energy_density
                - competition.preferred_root.result.state.semi_grand_free_energy_density
            ) <= 1e-7
            stable = competition.minimum_tested_curvatures[index] >= -competition.curvature_tolerance
            if (
                not nematic.stationary
                or state.second_rank_order_norm <= order_threshold
                or not preferred
                or not stable
                or signature_step > signature_tolerance
            ):
                raise RuntimeError("continued ordered root failed branch gates")
            residual = evaluate_chapter6_spherical_wlc_solvent_coexistence_point(
                nematic, competition, order_threshold=order_threshold
            )
            valid = bool(
                residual.tails_normalizable
                and residual.sampled_preferred
                and residual.tested_local_minimum
                and residual.isotropic.state.target_molecular_density < density
            )
            points.append(
                Chapter6SphericalWLCSolventBranchPoint(
                    float(density), competition, nematic, residual.isotropic,
                    residual, valid,
                    "equal_multiplier_ordered_branch_point" if valid else "equal_multiplier_branch_point_failed_gates",
                    signature, signature_step,
                )
            )
            if valid:
                continuation = state.field_coefficients.copy()
                previous_signature = signature.copy()
        except (ValueError, RuntimeError):
            points.append(
                Chapter6SphericalWLCSolventBranchPoint(
                    float(density), None, None, None, None, False,
                    "stationary_or_branch_gate_failed",
                )
            )
    valid = np.array([point.valid for point in points], dtype=bool)
    pressures = np.array([
        point.residual.pressure_residual if point.residual is not None else np.nan
        for point in points
    ])
    changes = _adjacent_solvent_pressure_changes(valid, pressures)
    valid_points = tuple(point for point in points if point.valid)
    status = _solvent_scan_status(len(valid_points), len(points), changes)
    return Chapter6SphericalWLCSolventBracketScan(
        tuple(points), valid_points, changes, bool(changes), status
    )


def solve_chapter6_spherical_wlc_solvent_coexistence(
    scan: Chapter6SphericalWLCSolventBracketScan,
    coexistence_tolerance: float = 2e-8,
    phase_tolerance: float = 1e-9,
    phase_max_iterations: int = 100,
    coexistence_max_iterations: int = 80,
    finite_difference_step: float = 1e-5,
    order_threshold: float = 1e-3,
    branch_signature_tolerance: float = 0.35,
) -> Chapter6SphericalWLCSolventCoexistenceRoot:
    """Bisect the first adjacent pressure bracket on one ordered branch."""

    tolerance = _positive(coexistence_tolerance, "coexistence_tolerance")
    signature_tolerance = _positive(
        branch_signature_tolerance, "branch_signature_tolerance"
    )
    if not scan.pressure_bracket_found or not scan.pressure_sign_change_indices:
        raise ValueError("scan must contain an adjacent pressure bracket")
    left_index, right_index = scan.pressure_sign_change_indices[0]
    endpoints = [scan.points[left_index], scan.points[right_index]]
    if any(not point.valid or point.residual is None for point in endpoints):
        raise ValueError("pressure bracket endpoints must both be valid")
    lower, upper = sorted(
        endpoints, key=lambda point: point.requested_nematic_molecular_density
    )
    if not (
        lower.residual.pressure_residual >= 0.0
        and upper.residual.pressure_residual <= 0.0
    ):
        raise ValueError("pressure bracket has the wrong sign direction")
    reference = upper.nematic.result.state
    base = reference.base_state
    common = dict(
        basis=reference.basis,
        beta=base.beta,
        stacking_energy=base.stacking_energy,
        geometry=reference.geometry,
        persistence_length=reference.propagator.persistence_length,
        solvent_reservoir_chemical_potential=(
            reference.solvent_reservoir_chemical_potential
        ),
        maier_saupe_strength=base.maier_saupe_strength,
    )

    def evaluate(density, seed_point):
        seed_state = seed_point.nematic.result.state
        root = solve_chapter6_spherical_wlc_solvent_phase(
            molecular_density=density,
            initial_field_coefficients=seed_state.field_coefficients,
            tolerance=phase_tolerance,
            max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            require_ordered=True,
            **common,
        )
        if not root.stationary:
            raise RuntimeError("ordered solvent branch was lost inside bracket")
        signature = _spherical_wlc_solvent_branch_signature(
            reference.basis, root.result.state.segment_harmonic_coefficients
        )
        step = float(
            np.linalg.norm(signature - seed_point.branch_signature)
            / max(1.0, np.linalg.norm(seed_point.branch_signature))
        )
        if step > signature_tolerance:
            raise RuntimeError("ordered solvent branch signature jumped")
        return (
            evaluate_chapter6_spherical_wlc_solvent_coexistence_point(
                root, order_threshold=order_threshold
            ),
            signature,
            step,
        )

    best = min(
        (lower.residual, upper.residual),
        key=lambda residual: abs(residual.pressure_residual),
    )
    pressure_history = [
        lower.residual.pressure_residual,
        upper.residual.pressure_residual,
    ]
    brackets = []
    signature_steps = []
    iterations = 0
    for iterations in range(1, int(coexistence_max_iterations) + 1):
        low_density = lower.requested_nematic_molecular_density
        high_density = upper.requested_nematic_molecular_density
        brackets.append((low_density, high_density))
        midpoint_density = 0.5 * (low_density + high_density)
        # Continue from the more strongly ordered, higher-density endpoint.
        # Reversing this direction can converge to the isotropic stationary root.
        try:
            midpoint, signature, step = evaluate(midpoint_density, upper)
        except RuntimeError:
            if abs(best.pressure_residual) < tolerance:
                break
            raise
        signature_steps.append(step)
        pressure_history.append(midpoint.pressure_residual)
        if abs(midpoint.pressure_residual) < abs(best.pressure_residual):
            best = midpoint
        point = Chapter6SphericalWLCSolventBranchPoint(
            midpoint_density, None, midpoint.nematic, midpoint.isotropic,
            midpoint, True, "pressure_bisection_branch_point", signature, step,
        )
        if midpoint.pressure_residual >= 0.0:
            lower = point
        else:
            upper = point
        if abs(best.pressure_residual) < tolerance:
            break

    best_state = best.nematic.result.state
    competition = classify_chapter6_spherical_wlc_solvent_roots(
        molecular_density=best_state.target_molecular_density,
        continuation_field=best_state.field_coefficients,
        phase_tolerance=phase_tolerance,
        phase_max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
        **common,
    )
    continuation_index = len(competition.roots) - 1
    continued = competition.roots[continuation_index]
    final = evaluate_chapter6_spherical_wlc_solvent_coexistence_point(
        continued, competition, order_threshold=order_threshold
    )
    final_signature = _spherical_wlc_solvent_branch_signature(
        reference.basis, continued.result.state.segment_harmonic_coefficients
    )
    best_signature = _spherical_wlc_solvent_branch_signature(
        reference.basis, best_state.segment_harmonic_coefficients
    )
    final_step = float(
        np.linalg.norm(final_signature - best_signature)
        / max(1.0, np.linalg.norm(best_signature))
    )
    signature_steps.append(final_step)
    converged = bool(
        abs(final.multiplier_residual) < tolerance
        and abs(final.pressure_residual) < tolerance
        and final.isotropic.state.target_molecular_density
        < final.nematic.result.state.target_molecular_density
        and final.tails_normalizable
        and final.sampled_preferred
        and final.tested_local_minimum
        and final_step <= signature_tolerance
    )
    return Chapter6SphericalWLCSolventCoexistenceRoot(
        final,
        tuple(pressure_history),
        tuple(brackets),
        tuple(signature_steps),
        float(max(signature_steps, default=0.0)),
        iterations,
        converged,
        "spherical_wlc_solvent_coexistence_converged" if converged else "spherical_wlc_solvent_coexistence_not_converged",
    )


def evaluate_chapter6_spherical_wlc_solvent_fractionation(
    coexistence: Chapter6SphericalWLCSolventCoexistenceRoot,
    lengths: np.ndarray,
) -> Chapter6SphericalWLCSolventFractionation:
    """Reconstruct exact phase length laws at requested integer lengths."""

    if not coexistence.converged:
        raise ValueError("coexistence root must be converged")
    requested = np.asarray(lengths)
    if (
        requested.ndim != 1
        or len(requested) == 0
        or not np.issubdtype(requested.dtype, np.integer)
        or np.any(requested < 1)
        or np.any(np.diff(requested) <= 0)
    ):
        raise ValueError("lengths must be strictly increasing positive integers")
    integers = requested.astype(int, copy=True)

    def reconstruct(state):
        propagator = evaluate_chapter6_spherical_wlc_propagator(
            state.basis,
            integers.astype(float),
            state.field_coefficients,
            state.propagator.persistence_length,
        )
        logs = (
            np.log(state.population.amplitude)
            + propagator.log_partition_factors
            - state.lambda_effective * integers
        )
        return np.exp(logs), logs

    isotropic = coexistence.result.isotropic.state
    nematic = coexistence.result.nematic.result.state
    rho_i, log_i = reconstruct(isotropic)
    rho_n, log_n = reconstruct(nematic)
    enrichment = np.exp(log_n - log_i)
    enriched = np.flatnonzero(enrichment > 1.0)

    def errors(state, values):
        return (
            abs(np.sum(values) - state.population.aggregate_density)
            / state.population.aggregate_density,
            abs(np.dot(integers, values) - state.population.molecular_density)
            / state.population.molecular_density,
        )

    ai, mi = errors(isotropic, rho_i)
    an, mn = errors(nematic, rho_n)
    return Chapter6SphericalWLCSolventFractionation(
        integers, rho_i, rho_n, enrichment,
        int(integers[enriched[0]]) if len(enriched) else None,
        float(nematic.population.mean_length / isotropic.population.mean_length),
        float(nematic.population.tail_exponent - isotropic.population.tail_exponent),
        ai, an, mi, mn,
    )


def evaluate_chapter6_spherical_wlc_solvent_parent(
    coexistence: Chapter6SphericalWLCSolventCoexistenceRoot,
    parent_molecular_density: float,
    parent_solvent_density: float | None = None,
) -> Chapter6SphericalWLCSolventParent:
    """Apply molecular and solvent lever rules along one tie line."""

    if not coexistence.converged:
        raise ValueError("coexistence root must be converged")
    parent = float(parent_molecular_density)
    isotropic = coexistence.result.isotropic.state
    nematic = coexistence.result.nematic.result.state
    low = isotropic.target_molecular_density
    high = nematic.target_molecular_density
    if not np.isfinite(parent) or not low <= parent <= high:
        raise ValueError("parent_molecular_density must lie inside the coexistence interval")
    phi_n = float((parent - low) / (high - low))
    phi_i = 1.0 - phi_n
    molecular = phi_i * low + phi_n * high
    reconstructed_solvent = (
        phi_i * isotropic.solvent_density
        + phi_n * nematic.solvent_density
    )
    if parent_solvent_density is None:
        parent_solvent = reconstructed_solvent
    else:
        parent_solvent = float(parent_solvent_density)
        if not np.isfinite(parent_solvent) or parent_solvent < 0.0:
            raise ValueError("parent_solvent_density must be finite and nonnegative")
    return Chapter6SphericalWLCSolventParent(
        parent, parent_solvent, phi_i, phi_n, molecular,
        reconstructed_solvent, abs(molecular - parent),
        abs(reconstructed_solvent - parent_solvent),
    )

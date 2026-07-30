"""Finite-persistence WLC closure with explicit hard-sphere solvent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    Chapter5WLCPropagatorState,
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter6_spherocylinder import (
    Chapter6SpherocylinderGeometry,
    chapter6_spherocylinder_geometry,
)


@dataclass(frozen=True)
class Chapter6WLCSolventPhaseState:
    """One finite-cutoff WLC aggregate phase in solvent equilibrium."""

    basis: Chapter5WLCBasis
    geometry: Chapter6SpherocylinderGeometry
    length_indices: np.ndarray
    physical_lengths: np.ndarray
    molecular_density: float
    aggregate_densities: np.ndarray
    aggregate_density: float
    solvent_density: float
    propagator: Chapter5WLCPropagatorState
    total_segment_odf_coefficients: np.ndarray
    total_order_parameter: float
    field_coefficients: np.ndarray
    target_field_coefficients: np.ndarray
    excluded_target_coefficients: np.ndarray
    meanfield_target_coefficients: np.ndarray
    mean_length: float
    terminal_molecular_weight: float


@dataclass(frozen=True)
class Chapter6WLCSolventPhaseResidual:
    """Field, annealed mass, aggregate-count, and solvent residuals."""

    state: Chapter6WLCSolventPhaseState
    monomer_chemical_potential_effective: float
    monomer_chemical_potential: float
    solvent_chemical_potential: float
    field_residuals: np.ndarray
    relative_mass_residual: float
    relative_aggregate_density_residual: float
    solvent_chemical_potential_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6WLCSolventPhaseRoot:
    """Damped-Newton root of one explicit-solvent WLC phase."""

    result: Chapter6WLCSolventPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSolventFreeEnergyState:
    """On-shell explicit-solvent WLC Helmholtz ledger."""

    phase: Chapter6WLCSolventPhaseState
    solvent_density: float
    aggregate_ideal_stacking_free_energy_density: float
    solvent_mixing_free_energy_density: float
    single_chain_free_energy_density: float
    isotropic_angular_excluded_free_energy_density: float
    anisotropic_angular_excluded_free_energy_density: float
    maier_saupe_free_energy_density: float
    orientation_independent_rod_pair_free_energy_density: float
    rod_solvent_free_energy_density: float
    solvent_solvent_free_energy_density: float
    free_energy_density: float


@dataclass(frozen=True)
class Chapter6WLCSolventThermodynamicState:
    """Density derivatives and pressure from the WLC-solvent ledger."""

    free_energy: Chapter6WLCSolventFreeEnergyState
    aggregate_chemical_potentials: np.ndarray
    solvent_chemical_potential: float
    osmotic_pressure: float
    virial_osmotic_pressure: float
    virial_identity_error: float


@dataclass(frozen=True)
class Chapter6WLCSolventTailDiagnostic:
    """Infinite-length exponent from the WLC generator spectrum."""

    dominant_eigenvalue: float
    monomer_chemical_potential_effective: float
    tail_exponent: float
    terminal_molecular_weight: float
    normalizable: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSolventCoexistenceResidual:
    """Monomer, solvent, and pressure residual at one I-N candidate."""

    isotropic: Chapter6WLCSolventPhaseRoot
    nematic: Chapter6WLCSolventPhaseRoot
    isotropic_thermodynamics: Chapter6WLCSolventThermodynamicState
    nematic_thermodynamics: Chapter6WLCSolventThermodynamicState
    isotropic_molecular_density: float
    nematic_molecular_density: float
    monomer_chemical_potential_residual: float
    solvent_chemical_potential_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    isotropic_tail: Chapter6WLCSolventTailDiagnostic
    nematic_tail: Chapter6WLCSolventTailDiagnostic


@dataclass(frozen=True)
class Chapter6WLCSolventCoexistenceRoot:
    """Branch-preserving explicit-solvent WLC I-N pressure root."""

    result: Chapter6WLCSolventCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSolventParentComposition:
    """Closed-parent molecular and solvent lever-rule reconstruction."""

    nematic_fraction: float
    parent_molecular_density: float
    parent_solvent_density: float
    isotropic_molecular_density: float
    nematic_molecular_density: float
    isotropic_solvent_density: float
    nematic_solvent_density: float


@dataclass(frozen=True)
class Chapter6WLCSolventRefinementPoint:
    """One solvent, persistence, modal, and length-cutoff coexistence point."""

    solvent_reservoir_chemical_potential: float
    persistence_length: float
    maximum_degree: int
    length_cutoff: int
    root: Chapter6WLCSolventCoexistenceRoot
    isotropic_mean_length: float
    nematic_mean_length: float
    isotropic_solvent_density: float
    nematic_solvent_density: float
    isotropic_tail_exponent: float
    nematic_tail_exponent: float
    terminal_molecular_weight: float
    phase_residual: float
    monomer_chemical_potential_residual: float
    solvent_chemical_potential_residual: float
    pressure_residual: float


@dataclass(frozen=True)
class Chapter6WLCSolventRefinementScan:
    """Ordered WLC-solvent refinement table and independent verdicts."""

    points: tuple[Chapter6WLCSolventRefinementPoint, ...]
    finite_roots_converged: bool
    tails_normalizable: bool
    length_cutoff_converged: bool
    modal_cutoff_converged: bool
    status: str


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def evaluate_chapter6_wlc_solvent_phase_residual(
    basis: Chapter5WLCBasis,
    length_indices: np.ndarray,
    molecular_density: float,
    field_coefficients: np.ndarray,
    monomer_chemical_potential_effective: float,
    log_aggregate_density: float,
    log_solvent_density: float,
    solvent_reservoir_chemical_potential: float,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter6WLCSolventPhaseResidual:
    """Evaluate the finite common-field WLC and solvent equations."""

    indices = np.asarray(length_indices, dtype=float)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("length_indices must be a nonempty vector")
    if not np.allclose(indices, np.arange(1, len(indices) + 1, dtype=float)):
        raise ValueError("length_indices must be consecutive from one")
    density = _positive(molecular_density, "molecular_density")
    length_unit = _positive(length_unit, "length_unit")
    diameter = _positive(rod_diameter, "rod_diameter")
    solvent_diameter = _nonnegative(solvent_diameter, "solvent_diameter")
    persistence = _positive(persistence_length, "persistence_length")
    beta = _positive(beta, "beta")
    strength = _nonnegative(maier_saupe_strength, "maier_saupe_strength")
    scalar_values = np.array(
        [
            stacking_energy,
            monomer_chemical_potential_effective,
            log_aggregate_density,
            log_solvent_density,
            solvent_reservoir_chemical_potential,
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(scalar_values)):
        raise ValueError("phase scalar parameters must be finite")
    field = np.asarray(field_coefficients, dtype=float)
    if field.shape != (len(basis.degrees) - 1,):
        raise ValueError("field_coefficients have the wrong shape")
    if np.any(~np.isfinite(field)):
        raise ValueError("field_coefficients must be finite")
    if not -700.0 < log_aggregate_density < 700.0:
        raise ValueError("log aggregate density is outside representable range")
    if not -700.0 < log_solvent_density < 700.0:
        raise ValueError("log solvent density is outside representable range")

    physical_lengths = length_unit * indices
    geometry = chapter6_spherocylinder_geometry(
        physical_lengths,
        diameter,
        solvent_diameter,
    )
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=indices,
        field_coefficients=field,
        persistence_length=persistence,
    )
    aggregate_density_trial = float(np.exp(log_aggregate_density))
    solvent_density = float(np.exp(log_solvent_density))
    common_cost = (
        beta * float(stacking_energy)
        + np.pi * diameter**2 * length_unit * density
        + 4.0 * np.pi * diameter**3 * aggregate_density_trial / 3.0
        + solvent_density * geometry.rod_solvent_constant
    )
    log_densities = (
        indices * float(monomer_chemical_potential_effective)
        + propagator.log_partition_factors
        - common_cost
    )
    if np.max(log_densities) > 700.0:
        raise ValueError("aggregate density overflow")
    aggregate_densities = np.exp(log_densities)
    actual_aggregate_density = float(np.sum(aggregate_densities))
    actual_molecular_density = float(np.dot(indices, aggregate_densities))
    if actual_aggregate_density <= 0.0 or actual_molecular_density <= 0.0:
        raise ValueError("aggregate mass underflow")

    segment_weights = indices * aggregate_densities
    total_modes = (
        segment_weights @ propagator.segment_odf_coefficients
        / actual_molecular_density
    )
    total_order = float(total_modes[1] / np.sqrt(5.0))
    excluded_target = (
        2.0
        * diameter
        * length_unit**2
        * density
        * basis.onsager_eigenvalues[1:]
        * total_modes[1:]
    )
    meanfield_target = np.zeros_like(field)
    meanfield_target[0] = (
        -strength
        * length_unit**2
        * density
        * total_order
        / np.sqrt(5.0)
    )
    target_field = excluded_target + meanfield_target
    field_residuals = field - target_field

    physical_monomer_mu = float(
        monomer_chemical_potential_effective
        + 2.0
        * diameter
        * basis.onsager_eigenvalues[0]
        * length_unit**2
        * density
        + np.pi
        * diameter**2
        * length_unit
        * aggregate_density_trial
        + solvent_density
        * geometry.rod_solvent_length_coefficient
        * length_unit
    )
    solvent_mu = float(
        np.log(solvent_density)
        + solvent_density * geometry.solvent_pair_excluded
        + np.dot(aggregate_densities, geometry.rod_solvent_excluded)
    )
    relative_mass = actual_molecular_density / density - 1.0
    relative_aggregate = (
        actual_aggregate_density / aggregate_density_trial - 1.0
    )
    solvent_residual = solvent_mu - float(solvent_reservoir_chemical_potential)
    residual_vector = np.concatenate(
        [
            field_residuals,
            np.array([relative_mass, relative_aggregate, solvent_residual]),
        ]
    )
    state = Chapter6WLCSolventPhaseState(
        basis=basis,
        geometry=geometry,
        length_indices=indices.copy(),
        physical_lengths=physical_lengths,
        molecular_density=actual_molecular_density,
        aggregate_densities=aggregate_densities,
        aggregate_density=actual_aggregate_density,
        solvent_density=solvent_density,
        propagator=propagator,
        total_segment_odf_coefficients=total_modes,
        total_order_parameter=total_order,
        field_coefficients=field.copy(),
        target_field_coefficients=target_field,
        excluded_target_coefficients=excluded_target,
        meanfield_target_coefficients=meanfield_target,
        mean_length=actual_molecular_density / actual_aggregate_density,
        terminal_molecular_weight=float(
            indices[-1] * aggregate_densities[-1] / actual_molecular_density
        ),
    )
    return Chapter6WLCSolventPhaseResidual(
        state=state,
        monomer_chemical_potential_effective=float(
            monomer_chemical_potential_effective
        ),
        monomer_chemical_potential=physical_monomer_mu,
        solvent_chemical_potential=solvent_mu,
        field_residuals=field_residuals,
        relative_mass_residual=float(relative_mass),
        relative_aggregate_density_residual=float(relative_aggregate),
        solvent_chemical_potential_residual=float(solvent_residual),
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def solve_chapter6_wlc_solvent_phase(
    basis: Chapter5WLCBasis,
    length_indices: np.ndarray,
    molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_monomer_chemical_potential_effective: float,
    initial_log_aggregate_density: float,
    initial_log_solvent_density: float,
    solvent_reservoir_chemical_potential: float,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
) -> Chapter6WLCSolventPhaseRoot:
    """Solve one finite-cutoff explicit-solvent WLC phase."""

    tolerance = _positive(tolerance, "tolerance")
    finite_difference_step = _positive(
        finite_difference_step,
        "finite_difference_step",
    )
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    initial = np.concatenate(
        [
            np.asarray(initial_field_coefficients, dtype=float),
            np.array(
                [
                    initial_monomer_chemical_potential_effective,
                    initial_log_aggregate_density,
                    initial_log_solvent_density,
                ]
            ),
        ]
    )
    expected = len(basis.degrees) + 2
    if initial.shape != (expected,) or np.any(~np.isfinite(initial)):
        raise ValueError("initial WLC-solvent phase vector has the wrong shape")

    def evaluate(vector: np.ndarray) -> Chapter6WLCSolventPhaseResidual:
        return evaluate_chapter6_wlc_solvent_phase_residual(
            basis=basis,
            length_indices=length_indices,
            molecular_density=molecular_density,
            field_coefficients=vector[:-3],
            monomer_chemical_potential_effective=float(vector[-3]),
            log_aggregate_density=float(vector[-2]),
            log_solvent_density=float(vector[-1]),
            solvent_reservoir_chemical_potential=(
                solvent_reservoir_chemical_potential
            ),
            beta=beta,
            stacking_energy=stacking_energy,
            length_unit=length_unit,
            rod_diameter=rod_diameter,
            solvent_diameter=solvent_diameter,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )

    vector = initial.copy()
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
            plus = vector.copy()
            plus[index] += step
            try:
                jacobian[:, index] = (
                    evaluate(plus).residual_vector - base
                ) / step
            except ValueError:
                minus = vector.copy()
                minus[index] -= step
                jacobian[:, index] = (
                    base - evaluate(minus).residual_vector
                ) / step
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
    converged = current.max_abs_residual < tolerance
    return Chapter6WLCSolventPhaseRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=bool(converged),
        status=(
            "wlc_solvent_phase_converged"
            if converged
            else "wlc_solvent_phase_not_converged"
        ),
    )


def evaluate_chapter6_wlc_solvent_free_energy(
    phase: Chapter6WLCSolventPhaseResidual,
    beta: float,
    stacking_energy: float,
    maier_saupe_strength: float = 0.0,
    solvent_density: float | None = None,
) -> Chapter6WLCSolventFreeEnergyState:
    """Evaluate the stationary-field Helmholtz density in equation (6)."""

    beta = _positive(beta, "beta")
    strength = _nonnegative(maier_saupe_strength, "maier_saupe_strength")
    stacking_energy = float(stacking_energy)
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    state = phase.state
    densities = state.aggregate_densities
    rho_s = (
        state.solvent_density
        if solvent_density is None
        else _positive(solvent_density, "solvent_density")
    )
    diameter = state.geometry.rod_diameter
    length_unit = float(state.physical_lengths[0] / state.length_indices[0])
    molecular_density = state.molecular_density
    modes = state.total_segment_odf_coefficients

    aggregate_ideal = float(
        np.dot(
            densities,
            np.log(densities) - 1.0 + beta * stacking_energy,
        )
    )
    solvent_mixing = float(rho_s * (np.log(rho_s) - 1.0))
    single_chain = float(
        -np.dot(densities, state.propagator.log_partition_factors)
    )
    angular_scale = diameter * length_unit**2 * molecular_density**2
    isotropic_angular = float(
        angular_scale * state.basis.onsager_eigenvalues[0]
    )
    anisotropic_angular = float(
        angular_scale
        * np.dot(
            state.basis.onsager_eigenvalues[1:],
            modes[1:] ** 2,
        )
    )
    order_density = length_unit * molecular_density * state.total_order_parameter
    meanfield = float(-0.5 * strength * order_density**2)
    orientation_independent = float(
        0.5
        * densities
        @ state.geometry.rod_pair_orientation_independent
        @ densities
    )
    rod_solvent = float(
        rho_s * np.dot(densities, state.geometry.rod_solvent_excluded)
    )
    solvent_solvent = float(
        0.5 * rho_s**2 * state.geometry.solvent_pair_excluded
    )
    total = (
        aggregate_ideal
        + solvent_mixing
        + single_chain
        + isotropic_angular
        - anisotropic_angular
        - meanfield
        + orientation_independent
        + rod_solvent
        + solvent_solvent
    )
    return Chapter6WLCSolventFreeEnergyState(
        phase=state,
        solvent_density=float(rho_s),
        aggregate_ideal_stacking_free_energy_density=aggregate_ideal,
        solvent_mixing_free_energy_density=solvent_mixing,
        single_chain_free_energy_density=single_chain,
        isotropic_angular_excluded_free_energy_density=isotropic_angular,
        anisotropic_angular_excluded_free_energy_density=anisotropic_angular,
        maier_saupe_free_energy_density=meanfield,
        orientation_independent_rod_pair_free_energy_density=(
            orientation_independent
        ),
        rod_solvent_free_energy_density=rod_solvent,
        solvent_solvent_free_energy_density=solvent_solvent,
        free_energy_density=float(total),
    )


def evaluate_chapter6_wlc_solvent_thermodynamics(
    phase: Chapter6WLCSolventPhaseResidual,
    beta: float,
    stacking_energy: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter6WLCSolventThermodynamicState:
    """Evaluate stationary aggregate/solvent derivatives and pressure."""

    if phase.max_abs_residual > 1e-7:
        raise ValueError("a field-stationary WLC-solvent phase is required")
    free = evaluate_chapter6_wlc_solvent_free_energy(
        phase,
        beta=beta,
        stacking_energy=stacking_energy,
        maier_saupe_strength=maier_saupe_strength,
    )
    state = phase.state
    densities = state.aggregate_densities
    lengths = state.length_indices
    diameter = state.geometry.rod_diameter
    length_unit = float(state.physical_lengths[0] / lengths[0])
    angular_constant_mu = (
        2.0
        * diameter
        * state.basis.onsager_eigenvalues[0]
        * length_unit**2
        * state.molecular_density
        * lengths
    )
    pair_constant_mu = (
        state.geometry.rod_pair_orientation_independent @ densities
    )
    aggregate_mu = (
        np.log(densities)
        + float(beta) * float(stacking_energy)
        - state.propagator.log_partition_factors
        + angular_constant_mu
        + pair_constant_mu
        + state.solvent_density * state.geometry.rod_solvent_excluded
    )
    solvent_mu = float(
        np.log(state.solvent_density)
        + state.solvent_density * state.geometry.solvent_pair_excluded
        + np.dot(densities, state.geometry.rod_solvent_excluded)
    )
    pressure = float(
        np.dot(densities, aggregate_mu)
        + state.solvent_density * solvent_mu
        - free.free_energy_density
    )
    physical_angular = (
        free.isotropic_angular_excluded_free_energy_density
        + free.anisotropic_angular_excluded_free_energy_density
    )
    virial = float(
        state.aggregate_density
        + state.solvent_density
        + physical_angular
        + free.maier_saupe_free_energy_density
        + free.orientation_independent_rod_pair_free_energy_density
        + free.rod_solvent_free_energy_density
        + free.solvent_solvent_free_energy_density
    )
    return Chapter6WLCSolventThermodynamicState(
        free_energy=free,
        aggregate_chemical_potentials=aggregate_mu,
        solvent_chemical_potential=solvent_mu,
        osmotic_pressure=pressure,
        virial_osmotic_pressure=virial,
        virial_identity_error=float(pressure - virial),
    )


def diagnose_chapter6_wlc_solvent_tail(
    root: Chapter6WLCSolventPhaseRoot,
) -> Chapter6WLCSolventTailDiagnostic:
    """Classify the infinite aggregate-length WLC tail in equation (8)."""

    if not root.converged:
        raise ValueError("a converged WLC-solvent phase root is required")
    dominant = root.result.state.propagator.dominant_eigenvalue
    exponent = float(
        root.result.monomer_chemical_potential_effective + dominant
    )
    return Chapter6WLCSolventTailDiagnostic(
        dominant_eigenvalue=dominant,
        monomer_chemical_potential_effective=(
            root.result.monomer_chemical_potential_effective
        ),
        tail_exponent=exponent,
        terminal_molecular_weight=(
            root.result.state.terminal_molecular_weight
        ),
        normalizable=bool(exponent < 0.0),
        status=(
            "wlc_solvent_tail_normalizable"
            if exponent < 0.0
            else "wlc_solvent_tail_non_normalizable"
        ),
    )


def _solve_chapter6_wlc_solvent_isotropic_phase(
    basis: Chapter5WLCBasis,
    length_indices: np.ndarray,
    molecular_density: float,
    solvent_reservoir_chemical_potential: float,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    persistence_length: float,
    maier_saupe_strength: float,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
    scalar_seed: tuple[float, float, float] | None = None,
) -> Chapter6WLCSolventPhaseRoot:
    density = float(molecular_density)
    if scalar_seed is None:
        mu_seed = -1.0
        aggregate_seed = max(1e-12, density / 2.0)
        solvent_seed = max(
            1e-12,
            float(np.exp(np.clip(solvent_reservoir_chemical_potential, -50, 50))),
        )
        scalar_seed = (
            mu_seed,
            float(np.log(aggregate_seed)),
            float(np.log(solvent_seed)),
        )
    return solve_chapter6_wlc_solvent_phase(
        basis=basis,
        length_indices=length_indices,
        molecular_density=density,
        initial_field_coefficients=np.zeros(len(basis.degrees) - 1),
        initial_monomer_chemical_potential_effective=scalar_seed[0],
        initial_log_aggregate_density=scalar_seed[1],
        initial_log_solvent_density=scalar_seed[2],
        solvent_reservoir_chemical_potential=solvent_reservoir_chemical_potential,
        beta=beta,
        stacking_energy=stacking_energy,
        length_unit=length_unit,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
        persistence_length=persistence_length,
        maier_saupe_strength=maier_saupe_strength,
        tolerance=tolerance,
        max_iterations=max_iterations,
        finite_difference_step=finite_difference_step,
    )


def evaluate_chapter6_wlc_solvent_coexistence_point(
    basis: Chapter5WLCBasis,
    length_indices: np.ndarray,
    nematic_molecular_density: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_field_coefficients: np.ndarray,
    initial_nematic_monomer_chemical_potential_effective: float,
    initial_nematic_log_aggregate_density: float,
    initial_nematic_log_solvent_density: float,
    solvent_reservoir_chemical_potential: float,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
) -> Chapter6WLCSolventCoexistenceResidual:
    """Eliminate isotropic density at fixed nematic density and reservoir."""

    nematic = solve_chapter6_wlc_solvent_phase(
        basis=basis,
        length_indices=length_indices,
        molecular_density=nematic_molecular_density,
        initial_field_coefficients=initial_nematic_field_coefficients,
        initial_monomer_chemical_potential_effective=(
            initial_nematic_monomer_chemical_potential_effective
        ),
        initial_log_aggregate_density=initial_nematic_log_aggregate_density,
        initial_log_solvent_density=initial_nematic_log_solvent_density,
        solvent_reservoir_chemical_potential=solvent_reservoir_chemical_potential,
        beta=beta,
        stacking_energy=stacking_energy,
        length_unit=length_unit,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
        persistence_length=persistence_length,
        maier_saupe_strength=maier_saupe_strength,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
    )
    if not nematic.converged:
        raise RuntimeError("nematic WLC-solvent phase did not converge")
    if nematic.result.state.total_order_parameter <= 1e-4:
        raise RuntimeError("ordered WLC-solvent branch was lost")
    target_mu = nematic.result.monomer_chemical_potential
    seed: tuple[float, float, float] | None = None

    def isotropic_at(
        density: float,
    ) -> tuple[float, Chapter6WLCSolventPhaseRoot]:
        nonlocal seed
        root = _solve_chapter6_wlc_solvent_isotropic_phase(
            basis=basis,
            length_indices=length_indices,
            molecular_density=density,
            solvent_reservoir_chemical_potential=(
                solvent_reservoir_chemical_potential
            ),
            beta=beta,
            stacking_energy=stacking_energy,
            length_unit=length_unit,
            rod_diameter=rod_diameter,
            solvent_diameter=solvent_diameter,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
            tolerance=min(phase_tolerance, 1e-10),
            max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            scalar_seed=seed,
        )
        if not root.converged:
            raise RuntimeError("isotropic WLC-solvent phase did not converge")
        state = root.result.state
        seed = (
            root.result.monomer_chemical_potential_effective,
            float(np.log(state.aggregate_density)),
            float(np.log(state.solvent_density)),
        )
        return root.result.monomer_chemical_potential - target_mu, root

    initial_density = _positive(
        initial_isotropic_molecular_density,
        "initial_isotropic_molecular_density",
    )
    lower_density = max(1e-10, 0.5 * initial_density)
    upper_density = 2.0 * initial_density
    lower_residual, lower = isotropic_at(lower_density)
    upper_residual, upper = isotropic_at(upper_density)
    for _ in range(80):
        if lower_residual <= 0.0 <= upper_residual:
            break
        if lower_residual > 0.0:
            upper_density, upper_residual, upper = (
                lower_density,
                lower_residual,
                lower,
            )
            lower_density *= 0.5
            lower_residual, lower = isotropic_at(lower_density)
        else:
            lower_density, lower_residual, lower = (
                upper_density,
                upper_residual,
                upper,
            )
            upper_density *= 2.0
            upper_residual, upper = isotropic_at(upper_density)
    else:
        raise RuntimeError("could not bracket isotropic WLC-solvent multiplier")

    isotropic = lower
    multiplier_residual = lower_residual
    for _ in range(100):
        midpoint_density = float(np.sqrt(lower_density * upper_density))
        midpoint_residual, midpoint = isotropic_at(midpoint_density)
        isotropic = midpoint
        multiplier_residual = midpoint_residual
        if abs(midpoint_residual) < 1e-11:
            break
        if midpoint_residual > 0.0:
            upper_density, upper_residual, upper = (
                midpoint_density,
                midpoint_residual,
                midpoint,
            )
        else:
            lower_density, lower_residual, lower = (
                midpoint_density,
                midpoint_residual,
                midpoint,
            )

    isotropic_thermo = evaluate_chapter6_wlc_solvent_thermodynamics(
        isotropic.result,
        beta=beta,
        stacking_energy=stacking_energy,
        maier_saupe_strength=maier_saupe_strength,
    )
    nematic_thermo = evaluate_chapter6_wlc_solvent_thermodynamics(
        nematic.result,
        beta=beta,
        stacking_energy=stacking_energy,
        maier_saupe_strength=maier_saupe_strength,
    )
    solvent_residual = float(
        isotropic.result.solvent_chemical_potential
        - nematic.result.solvent_chemical_potential
    )
    pressure_residual = float(
        isotropic_thermo.osmotic_pressure - nematic_thermo.osmotic_pressure
    )
    vector = np.array(
        [multiplier_residual, solvent_residual, pressure_residual],
        dtype=float,
    )
    return Chapter6WLCSolventCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_thermodynamics=isotropic_thermo,
        nematic_thermodynamics=nematic_thermo,
        isotropic_molecular_density=isotropic.result.state.molecular_density,
        nematic_molecular_density=nematic.result.state.molecular_density,
        monomer_chemical_potential_residual=float(multiplier_residual),
        solvent_chemical_potential_residual=solvent_residual,
        pressure_residual=pressure_residual,
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        isotropic_tail=diagnose_chapter6_wlc_solvent_tail(isotropic),
        nematic_tail=diagnose_chapter6_wlc_solvent_tail(nematic),
    )


def solve_chapter6_wlc_solvent_coexistence(
    basis: Chapter5WLCBasis,
    length_indices: np.ndarray,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_nematic_field_coefficients: np.ndarray,
    initial_nematic_monomer_chemical_potential_effective: float,
    initial_nematic_log_aggregate_density: float,
    initial_nematic_log_solvent_density: float,
    solvent_reservoir_chemical_potential: float,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 60,
    coexistence_max_iterations: int = 40,
    finite_difference_step: float = 1e-5,
) -> Chapter6WLCSolventCoexistenceRoot:
    """Solve pressure equality after eliminating both chemical potentials."""

    coexistence_tolerance = _positive(
        coexistence_tolerance,
        "coexistence_tolerance",
    )
    if coexistence_max_iterations < 1:
        raise ValueError("coexistence_max_iterations must be positive")

    def evaluate(
        nematic_density: float,
        isotropic_density_seed: float,
        field_seed: np.ndarray,
        mu_effective_seed: float,
        aggregate_density_seed: float,
        solvent_density_seed: float,
    ) -> Chapter6WLCSolventCoexistenceResidual:
        return evaluate_chapter6_wlc_solvent_coexistence_point(
            basis=basis,
            length_indices=length_indices,
            nematic_molecular_density=nematic_density,
            initial_isotropic_molecular_density=isotropic_density_seed,
            initial_nematic_field_coefficients=field_seed,
            initial_nematic_monomer_chemical_potential_effective=(
                mu_effective_seed
            ),
            initial_nematic_log_aggregate_density=float(
                np.log(aggregate_density_seed)
            ),
            initial_nematic_log_solvent_density=float(
                np.log(solvent_density_seed)
            ),
            solvent_reservoir_chemical_potential=(
                solvent_reservoir_chemical_potential
            ),
            beta=beta,
            stacking_energy=stacking_energy,
            length_unit=length_unit,
            rod_diameter=rod_diameter,
            solvent_diameter=solvent_diameter,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
        )

    current = evaluate(
        nematic_density=_positive(
            initial_nematic_molecular_density,
            "initial_nematic_molecular_density",
        ),
        isotropic_density_seed=initial_isotropic_molecular_density,
        field_seed=np.asarray(initial_nematic_field_coefficients, dtype=float),
        mu_effective_seed=initial_nematic_monomer_chemical_potential_effective,
        aggregate_density_seed=float(np.exp(initial_nematic_log_aggregate_density)),
        solvent_density_seed=float(np.exp(initial_nematic_log_solvent_density)),
    )
    best = current
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    bracket: tuple[
        Chapter6WLCSolventCoexistenceResidual,
        Chapter6WLCSolventCoexistenceResidual,
    ] | None = None
    branch_lost = False

    if current.max_abs_residual >= coexistence_tolerance:
        direction = 0.94 if current.pressure_residual < 0.0 else 1.06
        previous = current
        for _ in range(max(20, coexistence_max_iterations)):
            state = previous.nematic.result
            candidate_density = previous.nematic_molecular_density * direction
            try:
                candidate = evaluate(
                    nematic_density=candidate_density,
                    isotropic_density_seed=previous.isotropic_molecular_density,
                    field_seed=state.state.field_coefficients,
                    mu_effective_seed=state.monomer_chemical_potential_effective,
                    aggregate_density_seed=state.state.aggregate_density,
                    solvent_density_seed=state.state.solvent_density,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(abs(float(np.log(direction))))
            residual_history.append(candidate.max_abs_residual)
            if candidate.max_abs_residual < best.max_abs_residual:
                best = candidate
            if previous.pressure_residual * candidate.pressure_residual <= 0.0:
                bracket = (previous, candidate)
                break
            previous = candidate

    if bracket is not None:
        left, right = bracket
        if left.nematic_molecular_density > right.nematic_molecular_density:
            left, right = right, left
        for _ in range(coexistence_max_iterations):
            midpoint_density = float(
                np.sqrt(
                    left.nematic_molecular_density
                    * right.nematic_molecular_density
                )
            )
            seed = (
                left
                if abs(np.log(midpoint_density / left.nematic_molecular_density))
                <= abs(np.log(right.nematic_molecular_density / midpoint_density))
                else right
            )
            state = seed.nematic.result
            midpoint = evaluate(
                nematic_density=midpoint_density,
                isotropic_density_seed=seed.isotropic_molecular_density,
                field_seed=state.state.field_coefficients,
                mu_effective_seed=state.monomer_chemical_potential_effective,
                aggregate_density_seed=state.state.aggregate_density,
                solvent_density_seed=state.state.solvent_density,
            )
            step_history.append(
                abs(float(np.log(right.nematic_molecular_density / left.nematic_molecular_density)))
            )
            residual_history.append(midpoint.max_abs_residual)
            if midpoint.max_abs_residual < best.max_abs_residual:
                best = midpoint
            if midpoint.max_abs_residual < coexistence_tolerance:
                best = midpoint
                break
            if left.pressure_residual * midpoint.pressure_residual <= 0.0:
                right = midpoint
            else:
                left = midpoint

    finite_root = bool(
        best.max_abs_residual < coexistence_tolerance
        and best.nematic.result.state.total_order_parameter > 1e-4
        and best.isotropic_molecular_density < best.nematic_molecular_density
    )
    if finite_root and not (
        best.isotropic_tail.normalizable and best.nematic_tail.normalizable
    ):
        status = "wlc_solvent_tail_non_normalizable"
    elif finite_root:
        status = "wlc_solvent_binodal_converged"
    elif branch_lost:
        status = "wlc_solvent_ordered_branch_lost"
    else:
        status = "wlc_solvent_coexistence_not_converged"
    return Chapter6WLCSolventCoexistenceRoot(
        result=best,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=finite_root,
        status=status,
    )


def chapter6_wlc_solvent_parent_composition(
    root: Chapter6WLCSolventCoexistenceRoot,
    nematic_fraction: float,
) -> Chapter6WLCSolventParentComposition:
    """Reconstruct a closed parent from one semi-grand coexistence tie line."""

    if not root.converged:
        raise ValueError("a converged WLC-solvent coexistence root is required")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("nematic_fraction must lie between zero and one")
    result = root.result
    rho_i = result.isotropic_molecular_density
    rho_n = result.nematic_molecular_density
    solvent_i = result.isotropic.result.state.solvent_density
    solvent_n = result.nematic.result.state.solvent_density
    return Chapter6WLCSolventParentComposition(
        nematic_fraction=fraction,
        parent_molecular_density=float((1.0 - fraction) * rho_i + fraction * rho_n),
        parent_solvent_density=float(
            (1.0 - fraction) * solvent_i + fraction * solvent_n
        ),
        isotropic_molecular_density=rho_i,
        nematic_molecular_density=rho_n,
        isotropic_solvent_density=solvent_i,
        nematic_solvent_density=solvent_n,
    )


def _relative_change(left: float, right: float) -> float:
    return float(abs(left - right) / max(abs(left), abs(right), 1e-12))


def scan_chapter6_wlc_solvent_refinement(
    solvent_reservoir_chemical_potentials: tuple[float, ...],
    persistence_lengths: tuple[float, ...],
    maximum_degrees: tuple[int, ...],
    length_cutoffs: tuple[int, ...],
    quadrature_points: int,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    maier_saupe_strength: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 2e-5,
    phase_max_iterations: int = 60,
    coexistence_max_iterations: int = 40,
    finite_difference_step: float = 1e-5,
    convergence_tolerance: float = 0.08,
) -> Chapter6WLCSolventRefinementScan:
    """Continue coexistence across solvent, persistence, mode, and length."""

    if (
        not solvent_reservoir_chemical_potentials
        or not persistence_lengths
        or not maximum_degrees
        or not length_cutoffs
    ):
        raise ValueError("all WLC-solvent refinement axes must be nonempty")
    if any(value <= 0.0 for value in persistence_lengths):
        raise ValueError("persistence lengths must be positive")
    if any(value < 2 or value % 2 for value in maximum_degrees):
        raise ValueError("maximum degrees must be positive and even")
    if any(value < 1 for value in length_cutoffs):
        raise ValueError("length cutoffs must be positive")
    convergence_tolerance = _positive(
        convergence_tolerance,
        "convergence_tolerance",
    )

    points: list[Chapter6WLCSolventRefinementPoint] = []
    previous_solvent: dict[
        tuple[float, int, int], Chapter6WLCSolventRefinementPoint
    ] = {}
    for solvent_mu in solvent_reservoir_chemical_potentials:
        current_solvent: dict[
            tuple[float, int, int], Chapter6WLCSolventRefinementPoint
        ] = {}
        previous_persistence: dict[
            tuple[int, int], Chapter6WLCSolventRefinementPoint
        ] = {}
        for persistence in persistence_lengths:
            current_persistence: dict[
                tuple[int, int], Chapter6WLCSolventRefinementPoint
            ] = {}
            for degree_index, maximum_degree in enumerate(maximum_degrees):
                basis = even_legendre_wlc_basis(
                    maximum_degree,
                    quadrature_points,
                )
                previous_length: Chapter6WLCSolventRefinementPoint | None = None
                for length_cutoff in length_cutoffs:
                    seed = previous_solvent.get(
                        (persistence, maximum_degree, length_cutoff)
                    )
                    if seed is None:
                        seed = previous_persistence.get(
                            (maximum_degree, length_cutoff)
                        )
                    if seed is None and degree_index > 0:
                        seed = current_persistence.get(
                            (maximum_degrees[degree_index - 1], length_cutoff)
                        )
                    if seed is None:
                        seed = previous_length

                    mode_count = len(basis.degrees) - 1
                    field_seed = np.zeros(mode_count)
                    default = np.array([-1.0, -0.1, -0.02, -0.004, -0.001])
                    field_seed[: min(mode_count, len(default))] = default[
                        : min(mode_count, len(default))
                    ]
                    isotropic_seed = initial_isotropic_molecular_density
                    nematic_seed = initial_nematic_molecular_density
                    mu_effective_seed = -1.0
                    aggregate_seed = max(1e-12, nematic_seed / 3.0)
                    solvent_seed = max(
                        1e-12,
                        float(np.exp(np.clip(solvent_mu, -50, 50))),
                    )
                    if seed is not None:
                        previous = seed.root.result
                        previous_nematic = previous.nematic.result
                        old_field = previous_nematic.state.field_coefficients
                        field_seed[: min(mode_count, len(old_field))] = old_field[
                            : min(mode_count, len(old_field))
                        ]
                        isotropic_seed = previous.isotropic_molecular_density
                        nematic_seed = previous.nematic_molecular_density
                        mu_effective_seed = (
                            previous_nematic.monomer_chemical_potential_effective
                        )
                        aggregate_seed = previous_nematic.state.aggregate_density
                        solvent_seed = previous_nematic.state.solvent_density

                    root = solve_chapter6_wlc_solvent_coexistence(
                        basis=basis,
                        length_indices=np.arange(
                            1,
                            length_cutoff + 1,
                            dtype=float,
                        ),
                        initial_isotropic_molecular_density=isotropic_seed,
                        initial_nematic_molecular_density=nematic_seed,
                        initial_nematic_field_coefficients=field_seed,
                        initial_nematic_monomer_chemical_potential_effective=(
                            mu_effective_seed
                        ),
                        initial_nematic_log_aggregate_density=float(
                            np.log(aggregate_seed)
                        ),
                        initial_nematic_log_solvent_density=float(
                            np.log(solvent_seed)
                        ),
                        solvent_reservoir_chemical_potential=solvent_mu,
                        beta=beta,
                        stacking_energy=stacking_energy,
                        length_unit=length_unit,
                        rod_diameter=rod_diameter,
                        solvent_diameter=solvent_diameter,
                        persistence_length=persistence,
                        maier_saupe_strength=maier_saupe_strength,
                        phase_tolerance=phase_tolerance,
                        coexistence_tolerance=coexistence_tolerance,
                        phase_max_iterations=phase_max_iterations,
                        coexistence_max_iterations=coexistence_max_iterations,
                        finite_difference_step=finite_difference_step,
                    )
                    result = root.result
                    iso_state = result.isotropic.result.state
                    nem_state = result.nematic.result.state
                    point = Chapter6WLCSolventRefinementPoint(
                        solvent_reservoir_chemical_potential=float(solvent_mu),
                        persistence_length=float(persistence),
                        maximum_degree=int(maximum_degree),
                        length_cutoff=int(length_cutoff),
                        root=root,
                        isotropic_mean_length=iso_state.mean_length,
                        nematic_mean_length=nem_state.mean_length,
                        isotropic_solvent_density=iso_state.solvent_density,
                        nematic_solvent_density=nem_state.solvent_density,
                        isotropic_tail_exponent=result.isotropic_tail.tail_exponent,
                        nematic_tail_exponent=result.nematic_tail.tail_exponent,
                        terminal_molecular_weight=nem_state.terminal_molecular_weight,
                        phase_residual=max(
                            result.isotropic.result.max_abs_residual,
                            result.nematic.result.max_abs_residual,
                        ),
                        monomer_chemical_potential_residual=abs(
                            result.monomer_chemical_potential_residual
                        ),
                        solvent_chemical_potential_residual=abs(
                            result.solvent_chemical_potential_residual
                        ),
                        pressure_residual=abs(result.pressure_residual),
                    )
                    points.append(point)
                    current_persistence[(maximum_degree, length_cutoff)] = point
                    current_solvent[(persistence, maximum_degree, length_cutoff)] = point
                    previous_length = point
            previous_persistence = current_persistence
        previous_solvent = current_solvent

    finite_roots = bool(all(point.root.converged for point in points))
    final_length = length_cutoffs[-1]
    tails = bool(
        all(
            point.isotropic_tail_exponent < 0.0
            and point.nematic_tail_exponent < 0.0
            for point in points
            if point.length_cutoff == final_length
        )
    )
    length_converged = len(length_cutoffs) >= 2
    if length_converged:
        for solvent_mu in solvent_reservoir_chemical_potentials:
            for persistence in persistence_lengths:
                for degree in maximum_degrees:
                    subset = [
                        point
                        for point in points
                        if point.solvent_reservoir_chemical_potential == solvent_mu
                        and point.persistence_length == persistence
                        and point.maximum_degree == degree
                    ]
                    left, right = subset[-2:]
                    values = (
                        _relative_change(
                            left.root.result.isotropic_molecular_density,
                            right.root.result.isotropic_molecular_density,
                        ),
                        _relative_change(
                            left.root.result.nematic_molecular_density,
                            right.root.result.nematic_molecular_density,
                        ),
                        _relative_change(
                            left.nematic_mean_length,
                            right.nematic_mean_length,
                        ),
                    )
                    length_converged = length_converged and max(values) < convergence_tolerance
    modal_converged = len(maximum_degrees) >= 2
    if modal_converged:
        for solvent_mu in solvent_reservoir_chemical_potentials:
            for persistence in persistence_lengths:
                subset = [
                    point
                    for point in points
                    if point.solvent_reservoir_chemical_potential == solvent_mu
                    and point.persistence_length == persistence
                    and point.length_cutoff == final_length
                ]
                left, right = subset[-2:]
                values = (
                    _relative_change(
                        left.root.result.isotropic_molecular_density,
                        right.root.result.isotropic_molecular_density,
                    ),
                    _relative_change(
                        left.root.result.nematic_molecular_density,
                        right.root.result.nematic_molecular_density,
                    ),
                    _relative_change(
                        left.nematic_mean_length,
                        right.nematic_mean_length,
                    ),
                )
                modal_converged = modal_converged and max(values) < convergence_tolerance

    if not finite_roots:
        status = "wlc_solvent_coexistence_not_converged"
    elif not tails:
        status = "wlc_solvent_tail_non_normalizable"
    elif not length_converged:
        status = "wlc_solvent_length_cutoff_not_converged"
    elif not modal_converged:
        status = "wlc_solvent_modal_cutoff_not_converged"
    else:
        status = "wlc_solvent_binodal_converged"
    return Chapter6WLCSolventRefinementScan(
        points=tuple(points),
        finite_roots_converged=finite_roots,
        tails_normalizable=tails,
        length_cutoff_converged=bool(length_converged),
        modal_cutoff_converged=bool(modal_converged),
        status=status,
    )

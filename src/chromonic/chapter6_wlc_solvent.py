"""Finite-persistence WLC closure with explicit hard-sphere solvent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    Chapter5WLCPropagatorState,
    evaluate_chapter5_wlc_propagator,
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

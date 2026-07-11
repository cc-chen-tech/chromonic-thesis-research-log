"""Explicit-solvent hard-spherocylinder closure for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCBasis


@dataclass(frozen=True)
class Chapter6SpherocylinderGeometry:
    """Exact second-virial pair geometry for rods and spherical solvent."""

    lengths: np.ndarray
    rod_diameter: float
    solvent_diameter: float
    rod_pair_orientation_independent: np.ndarray
    angular_pair_prefactors: np.ndarray
    rod_solvent_excluded: np.ndarray
    rod_solvent_length_coefficient: float
    rod_solvent_constant: float
    solvent_pair_excluded: float


@dataclass(frozen=True)
class Chapter6SpherocylinderFreeEnergyState:
    """One derivative-consistent hard-body and mean-field Helmholtz ledger."""

    basis: Chapter5WLCBasis
    geometry: Chapter6SpherocylinderGeometry
    aggregate_densities: np.ndarray
    distributions: np.ndarray
    solvent_density: float
    beta: float
    stacking_energy: float
    maier_saupe_strength: float
    aggregate_density: float
    molecular_length_density: float
    order_parameters: np.ndarray
    maier_saupe_order_density: float
    odf_coefficients: np.ndarray
    pair_angular_averages: np.ndarray
    stacking_free_energy_density: float
    aggregate_mixing_free_energy_density: float
    solvent_mixing_free_energy_density: float
    orientational_free_energy_density: float
    rod_rod_free_energy_density: float
    rod_solvent_free_energy_density: float
    solvent_solvent_free_energy_density: float
    maier_saupe_free_energy_density: float
    free_energy_density: float


@dataclass(frozen=True)
class Chapter6SpherocylinderPhaseState:
    """Finite-cutoff common-field state for one homogeneous phase."""

    basis: Chapter5WLCBasis
    length_indices: np.ndarray
    physical_lengths: np.ndarray
    molecular_density: float
    aggregate_densities: np.ndarray
    aggregate_density: float
    solvent_density: float
    distributions: np.ndarray
    log_partition_factors: np.ndarray
    odf_coefficients: np.ndarray
    order_parameters: np.ndarray
    total_order_parameter: float
    maier_saupe_order_density: float
    field_coefficients: np.ndarray
    field_values: np.ndarray
    target_field_coefficients: np.ndarray
    excluded_target_coefficients: np.ndarray
    meanfield_target_coefficients: np.ndarray
    mean_length: float
    terminal_molecular_weight: float


@dataclass(frozen=True)
class Chapter6SpherocylinderPhaseResidual:
    """Common-field, mass, aggregate-count, and solvent residual."""

    state: Chapter6SpherocylinderPhaseState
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
class Chapter6SpherocylinderPhaseRoot:
    """Damped-Newton solution of one explicit-solvent phase."""

    result: Chapter6SpherocylinderPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter6SpherocylinderThermodynamicState:
    """Density derivatives and pressure from one Helmholtz ledger."""

    free_energy: Chapter6SpherocylinderFreeEnergyState
    aggregate_chemical_potentials: np.ndarray
    solvent_chemical_potential: float
    osmotic_pressure: float
    virial_osmotic_pressure: float
    virial_identity_error: float


@dataclass(frozen=True)
class Chapter6SpherocylinderTailDiagnostic:
    """Exact finite-modal large-length exponent on the angular grid."""

    minimum_field: float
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


def chapter6_spherocylinder_geometry(
    lengths: np.ndarray,
    rod_diameter: float,
    solvent_diameter: float,
) -> Chapter6SpherocylinderGeometry:
    """Return analytic rod-rod, rod-solvent, and solvent pair volumes."""

    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths < 0.0):
        raise ValueError("lengths must be finite and nonnegative")
    diameter = _positive(rod_diameter, "rod_diameter")
    solvent_diameter = _nonnegative(
        solvent_diameter,
        "solvent_diameter",
    )

    pair_constant = (
        np.pi
        * diameter**2
        * (lengths[:, None] + lengths[None, :])
        + 4.0 * np.pi * diameter**3 / 3.0
    )
    angular_prefactors = (
        2.0
        * diameter
        * lengths[:, None]
        * lengths[None, :]
    )
    summed_diameter = diameter + solvent_diameter
    cross_length = np.pi * summed_diameter**2 / 4.0
    cross_constant = np.pi * summed_diameter**3 / 6.0
    rod_solvent = cross_length * lengths + cross_constant
    solvent_pair = 4.0 * np.pi * solvent_diameter**3 / 3.0
    return Chapter6SpherocylinderGeometry(
        lengths=lengths.copy(),
        rod_diameter=diameter,
        solvent_diameter=solvent_diameter,
        rod_pair_orientation_independent=pair_constant,
        angular_pair_prefactors=angular_prefactors,
        rod_solvent_excluded=rod_solvent,
        rod_solvent_length_coefficient=float(cross_length),
        rod_solvent_constant=float(cross_constant),
        solvent_pair_excluded=float(solvent_pair),
    )


def evaluate_chapter6_spherocylinder_free_energy(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    distributions: np.ndarray,
    solvent_density: float,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    solvent_diameter: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter6SpherocylinderFreeEnergyState:
    """Evaluate the unified second-virial Helmholtz free-energy density."""

    geometry = chapter6_spherocylinder_geometry(
        lengths=lengths,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
    )
    densities = np.asarray(aggregate_densities, dtype=float)
    if densities.shape != geometry.lengths.shape:
        raise ValueError("aggregate_densities must match lengths")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    solvent_density = _positive(solvent_density, "solvent_density")
    beta = _positive(beta, "beta")
    stacking_energy = float(stacking_energy)
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    strength = _nonnegative(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    distributions = np.asarray(distributions, dtype=float)
    expected_shape = (len(densities), len(basis.grid.nodes))
    if distributions.shape != expected_shape:
        raise ValueError("distributions have the wrong shape")
    if np.any(~np.isfinite(distributions)) or np.any(distributions <= 0.0):
        raise ValueError("distributions must be finite and positive")
    normalizations = distributions @ basis.grid.weights
    normalized = distributions / normalizations[:, None]

    coefficients = (
        normalized * basis.grid.weights[None, :]
    ) @ basis.basis_values.T
    pair_angular = (
        coefficients * basis.onsager_eigenvalues[None, :]
    ) @ coefficients.T
    pair_angular = 0.5 * (pair_angular + pair_angular.T)
    p2 = basis.basis_values[1] / np.sqrt(5.0)
    order_parameters = (normalized * basis.grid.weights[None, :]) @ p2
    aggregate_density = float(np.sum(densities))
    molecular_density = float(np.dot(densities, geometry.lengths))
    order_density = float(
        np.dot(densities * geometry.lengths, order_parameters)
    )

    stacking = beta * stacking_energy * aggregate_density
    aggregate_mixing = float(
        np.sum(densities * (np.log(densities) - 1.0))
    )
    solvent_mixing = float(
        solvent_density * (np.log(solvent_density) - 1.0)
    )
    orientational = float(
        np.sum(
            densities[:, None]
            * basis.grid.weights[None, :]
            * normalized
            * np.log(normalized)
        )
    )
    pair_excluded = (
        geometry.rod_pair_orientation_independent
        + geometry.angular_pair_prefactors * pair_angular
    )
    rod_rod = float(0.5 * densities @ pair_excluded @ densities)
    rod_solvent = float(
        solvent_density * np.dot(densities, geometry.rod_solvent_excluded)
    )
    solvent_solvent = float(
        0.5 * solvent_density**2 * geometry.solvent_pair_excluded
    )
    meanfield = float(-0.5 * strength * order_density**2)
    total = (
        stacking
        + aggregate_mixing
        + solvent_mixing
        + orientational
        + rod_rod
        + rod_solvent
        + solvent_solvent
        + meanfield
    )
    return Chapter6SpherocylinderFreeEnergyState(
        basis=basis,
        geometry=geometry,
        aggregate_densities=densities.copy(),
        distributions=normalized,
        solvent_density=solvent_density,
        beta=beta,
        stacking_energy=stacking_energy,
        maier_saupe_strength=strength,
        aggregate_density=aggregate_density,
        molecular_length_density=molecular_density,
        order_parameters=order_parameters,
        maier_saupe_order_density=order_density,
        odf_coefficients=coefficients,
        pair_angular_averages=pair_angular,
        stacking_free_energy_density=float(stacking),
        aggregate_mixing_free_energy_density=aggregate_mixing,
        solvent_mixing_free_energy_density=solvent_mixing,
        orientational_free_energy_density=orientational,
        rod_rod_free_energy_density=rod_rod,
        rod_solvent_free_energy_density=rod_solvent,
        solvent_solvent_free_energy_density=solvent_solvent,
        maier_saupe_free_energy_density=meanfield,
        free_energy_density=float(total),
    )


def evaluate_chapter6_spherocylinder_phase_residual(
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
    maier_saupe_strength: float = 0.0,
) -> Chapter6SpherocylinderPhaseResidual:
    """Evaluate the finite common-field explicit-solvent phase equations."""

    indices = np.asarray(length_indices, dtype=float)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("length_indices must be a nonempty vector")
    if np.any(~np.isfinite(indices)) or np.any(indices <= 0.0):
        raise ValueError("length_indices must be finite and positive")
    if not np.allclose(indices, np.arange(1, len(indices) + 1, dtype=float)):
        raise ValueError("length_indices must be consecutive from one")
    molecular_density = _positive(molecular_density, "molecular_density")
    length_unit = _positive(length_unit, "length_unit")
    diameter = _positive(rod_diameter, "rod_diameter")
    solvent_diameter = _nonnegative(
        solvent_diameter,
        "solvent_diameter",
    )
    beta = _positive(beta, "beta")
    strength = _nonnegative(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    stacking_energy = float(stacking_energy)
    solvent_reservoir_chemical_potential = float(
        solvent_reservoir_chemical_potential
    )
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

    physical_lengths = length_unit * indices
    field_values = field @ basis.basis_values[1:]
    log_weights = -physical_lengths[:, None] * field_values[None, :]
    shifts = np.max(log_weights, axis=1)
    shifted = np.exp(log_weights - shifts[:, None])
    shifted_partitions = shifted @ basis.grid.weights
    if np.any(shifted_partitions <= 0.0):
        raise ValueError("orientation partition factor underflowed")
    log_partitions = shifts + np.log(shifted_partitions)
    distributions = np.exp(log_weights - log_partitions[:, None])
    odf_coefficients = (
        distributions * basis.grid.weights[None, :]
    ) @ basis.basis_values.T
    order_parameters = odf_coefficients[:, 1] / np.sqrt(5.0)

    aggregate_density_trial = float(np.exp(log_aggregate_density))
    solvent_density = float(np.exp(log_solvent_density))
    geometry = chapter6_spherocylinder_geometry(
        physical_lengths,
        diameter,
        solvent_diameter,
    )
    common_cost = (
        beta * stacking_energy
        + np.pi * diameter**2 * length_unit * molecular_density
        + 4.0 * np.pi * diameter**3 * aggregate_density_trial / 3.0
        + solvent_density * geometry.rod_solvent_constant
    )
    log_densities = (
        indices * float(monomer_chemical_potential_effective)
        + log_partitions
        - common_cost
    )
    if np.max(log_densities) > 700.0:
        raise ValueError("aggregate density overflow")
    aggregate_densities = np.exp(log_densities)
    actual_aggregate_density = float(np.sum(aggregate_densities))
    actual_molecular_density = float(
        np.dot(indices, aggregate_densities)
    )
    weighted_modes = np.sum(
        aggregate_densities[:, None]
        * physical_lengths[:, None]
        * odf_coefficients[:, 1:],
        axis=0,
    )
    excluded_target = (
        2.0
        * diameter
        * basis.onsager_eigenvalues[1:]
        * weighted_modes
    )
    order_density = float(
        np.dot(
            aggregate_densities * physical_lengths,
            order_parameters,
        )
    )
    meanfield_target = np.zeros_like(field)
    meanfield_target[0] = -strength * order_density / np.sqrt(5.0)
    target_field = excluded_target + meanfield_target
    field_residuals = field - target_field

    physical_monomer_mu = float(
        monomer_chemical_potential_effective
        + np.pi * diameter**2 * length_unit * aggregate_density_trial
        + solvent_density
        * geometry.rod_solvent_length_coefficient
        * length_unit
    )
    solvent_mu = float(
        np.log(solvent_density)
        + solvent_density * geometry.solvent_pair_excluded
        + np.dot(aggregate_densities, geometry.rod_solvent_excluded)
    )
    relative_mass = actual_molecular_density / molecular_density - 1.0
    relative_aggregate = (
        actual_aggregate_density / aggregate_density_trial - 1.0
    )
    solvent_residual = (
        solvent_mu - solvent_reservoir_chemical_potential
    )
    residual_vector = np.concatenate(
        [
            field_residuals,
            np.array(
                [relative_mass, relative_aggregate, solvent_residual],
                dtype=float,
            ),
        ]
    )
    total_order = float(
        order_density / (length_unit * actual_molecular_density)
    )
    state = Chapter6SpherocylinderPhaseState(
        basis=basis,
        length_indices=indices.copy(),
        physical_lengths=physical_lengths,
        molecular_density=actual_molecular_density,
        aggregate_densities=aggregate_densities,
        aggregate_density=actual_aggregate_density,
        solvent_density=solvent_density,
        distributions=distributions,
        log_partition_factors=log_partitions,
        odf_coefficients=odf_coefficients,
        order_parameters=order_parameters,
        total_order_parameter=total_order,
        maier_saupe_order_density=order_density,
        field_coefficients=field.copy(),
        field_values=field_values,
        target_field_coefficients=target_field,
        excluded_target_coefficients=excluded_target,
        meanfield_target_coefficients=meanfield_target,
        mean_length=actual_molecular_density / actual_aggregate_density,
        terminal_molecular_weight=float(
            indices[-1] * aggregate_densities[-1] / actual_molecular_density
        ),
    )
    return Chapter6SpherocylinderPhaseResidual(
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


def _solve_spherocylinder_damped_newton(
    initial_vector: np.ndarray,
    evaluate,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
):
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
    return vector, current, tuple(residual_history), tuple(step_history)


def solve_chapter6_spherocylinder_phase(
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
    maier_saupe_strength: float = 0.0,
    tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
) -> Chapter6SpherocylinderPhaseRoot:
    """Solve one finite-cutoff common-field phase by damped Newton."""

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    initial = np.concatenate(
        [
            np.asarray(initial_field_coefficients, dtype=float),
            np.array(
                [
                    initial_monomer_chemical_potential_effective,
                    initial_log_aggregate_density,
                    initial_log_solvent_density,
                ],
                dtype=float,
            ),
        ]
    )
    if initial.shape != (len(basis.degrees) + 2,):
        raise ValueError("initial phase vector has the wrong shape")
    if np.any(~np.isfinite(initial)):
        raise ValueError("initial phase vector must be finite")

    def evaluate(vector: np.ndarray) -> Chapter6SpherocylinderPhaseResidual:
        return evaluate_chapter6_spherocylinder_phase_residual(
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
            maier_saupe_strength=maier_saupe_strength,
        )

    _, result, residual_history, step_history = (
        _solve_spherocylinder_damped_newton(
            initial_vector=initial,
            evaluate=evaluate,
            tolerance=tolerance,
            max_iterations=max_iterations,
            finite_difference_step=finite_difference_step,
        )
    )
    converged = result.max_abs_residual < tolerance
    return Chapter6SpherocylinderPhaseRoot(
        result=result,
        residual_norm_history=residual_history,
        step_norm_history=step_history,
        iterations=len(step_history),
        converged=converged,
        status=(
            "spherocylinder_phase_converged"
            if converged
            else "spherocylinder_phase_not_converged"
        ),
    )


def evaluate_chapter6_spherocylinder_thermodynamics(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    distributions: np.ndarray,
    solvent_density: float,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    solvent_diameter: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter6SpherocylinderThermodynamicState:
    """Evaluate all fixed-ODF density derivatives and pressure."""

    free = evaluate_chapter6_spherocylinder_free_energy(
        basis=basis,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        distributions=distributions,
        solvent_density=solvent_density,
        beta=beta,
        stacking_energy=stacking_energy,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
        maier_saupe_strength=maier_saupe_strength,
    )
    densities = free.aggregate_densities
    orientational = np.sum(
        free.distributions
        * np.log(free.distributions)
        * basis.grid.weights[None, :],
        axis=1,
    )
    pair_excluded = (
        free.geometry.rod_pair_orientation_independent
        + free.geometry.angular_pair_prefactors
        * free.pair_angular_averages
    )
    rod_pair_mu = pair_excluded @ densities
    meanfield_mu = (
        -free.maier_saupe_strength
        * free.maier_saupe_order_density
        * free.geometry.lengths
        * free.order_parameters
    )
    aggregate_mu = (
        free.beta * free.stacking_energy
        + np.log(densities)
        + orientational
        + rod_pair_mu
        + free.solvent_density * free.geometry.rod_solvent_excluded
        + meanfield_mu
    )
    solvent_mu = float(
        np.log(free.solvent_density)
        + free.solvent_density * free.geometry.solvent_pair_excluded
        + np.dot(densities, free.geometry.rod_solvent_excluded)
    )
    pressure = float(
        np.dot(densities, aggregate_mu)
        + free.solvent_density * solvent_mu
        - free.free_energy_density
    )
    virial_pressure = float(
        free.aggregate_density
        + free.solvent_density
        + free.rod_rod_free_energy_density
        + free.rod_solvent_free_energy_density
        + free.solvent_solvent_free_energy_density
        + free.maier_saupe_free_energy_density
    )
    return Chapter6SpherocylinderThermodynamicState(
        free_energy=free,
        aggregate_chemical_potentials=aggregate_mu,
        solvent_chemical_potential=solvent_mu,
        osmotic_pressure=pressure,
        virial_osmotic_pressure=virial_pressure,
        virial_identity_error=float(pressure - virial_pressure),
    )


def diagnose_chapter6_spherocylinder_tail(
    root: Chapter6SpherocylinderPhaseRoot,
) -> Chapter6SpherocylinderTailDiagnostic:
    """Classify the annealed large-length tail from the common field."""

    if not root.converged:
        raise ValueError("a converged spherocylinder phase root is required")
    minimum_field = float(np.min(root.result.state.field_values))
    exponent = float(
        root.result.monomer_chemical_potential_effective - minimum_field
    )
    normalizable = exponent < 0.0
    return Chapter6SpherocylinderTailDiagnostic(
        minimum_field=minimum_field,
        monomer_chemical_potential_effective=(
            root.result.monomer_chemical_potential_effective
        ),
        tail_exponent=exponent,
        terminal_molecular_weight=(
            root.result.state.terminal_molecular_weight
        ),
        normalizable=normalizable,
        status=(
            "spherocylinder_tail_normalizable"
            if normalizable
            else "spherocylinder_tail_non_normalizable"
        ),
    )

"""Explicit-solvent hard-spherocylinder closure for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    even_legendre_wlc_basis,
)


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


@dataclass(frozen=True)
class Chapter6SpherocylinderCoexistenceResidual:
    """Multiplier-eliminated explicit-solvent I-N residual."""

    isotropic: Chapter6SpherocylinderPhaseRoot
    nematic: Chapter6SpherocylinderPhaseRoot
    isotropic_thermodynamics: Chapter6SpherocylinderThermodynamicState
    nematic_thermodynamics: Chapter6SpherocylinderThermodynamicState
    isotropic_molecular_density: float
    nematic_molecular_density: float
    monomer_chemical_potential_residual: float
    solvent_chemical_potential_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    isotropic_tail: Chapter6SpherocylinderTailDiagnostic
    nematic_tail: Chapter6SpherocylinderTailDiagnostic


@dataclass(frozen=True)
class Chapter6SpherocylinderCoexistenceRoot:
    """Branch-preserving pressure root at fixed solvent chemical potential."""

    result: Chapter6SpherocylinderCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter6SpherocylinderParentComposition:
    """Closed-parent composition generated from one coexistence tie line."""

    nematic_fraction: float
    molecular_density: float
    solvent_density: float
    aggregate_densities: np.ndarray


@dataclass(frozen=True)
class Chapter6SpherocylinderRefinementPoint:
    """One solvent, modal-cutoff, and length-cutoff coexistence point."""

    solvent_reservoir_chemical_potential: float
    maximum_degree: int
    length_cutoff: int
    root: Chapter6SpherocylinderCoexistenceRoot
    isotropic_mean_length: float
    nematic_mean_length: float
    isotropic_solvent_density: float
    nematic_solvent_density: float
    terminal_molecular_weight: float
    tail_exponent: float
    phase_residual: float
    monomer_chemical_potential_residual: float
    solvent_chemical_potential_residual: float
    pressure_residual: float


@dataclass(frozen=True)
class Chapter6SpherocylinderRefinementScan:
    """Ordered cutoff table and bounded explicit-solvent verdict."""

    points: tuple[Chapter6SpherocylinderRefinementPoint, ...]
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
    if np.any(~np.isfinite(densities)) or np.any(densities < 0.0):
        raise ValueError("aggregate_densities must be finite and nonnegative")
    if not np.any(densities > 0.0):
        raise ValueError("at least one aggregate density must be positive")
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
    if np.any(~np.isfinite(distributions)) or np.any(distributions < 0.0):
        raise ValueError("distributions must be finite and nonnegative")
    normalizations = np.einsum(
        "ni,i->n",
        distributions,
        basis.grid.weights,
        optimize=False,
    )
    if np.any(normalizations <= 0.0):
        raise ValueError("each distribution must have positive support")
    normalized = distributions / normalizations[:, None]

    coefficients = np.einsum(
        "ni,ai->na",
        normalized * basis.grid.weights[None, :],
        basis.basis_values,
        optimize=False,
    )
    pair_angular = np.einsum(
        "na,a,ma->nm",
        coefficients,
        basis.onsager_eigenvalues,
        coefficients,
        optimize=False,
    )
    pair_angular = 0.5 * (pair_angular + pair_angular.T)
    p2 = basis.basis_values[1] / np.sqrt(5.0)
    order_parameters = np.einsum(
        "ni,i->n",
        normalized * basis.grid.weights[None, :],
        p2,
        optimize=False,
    )
    aggregate_density = float(np.sum(densities))
    molecular_density = float(np.dot(densities, geometry.lengths))
    order_density = float(
        np.dot(densities * geometry.lengths, order_parameters)
    )

    stacking = beta * stacking_energy * aggregate_density
    positive_densities = densities > 0.0
    aggregate_mixing = float(
        np.sum(
            densities[positive_densities]
            * (np.log(densities[positive_densities]) - 1.0)
        )
    )
    solvent_mixing = float(
        solvent_density * (np.log(solvent_density) - 1.0)
    )
    log_normalized = np.zeros_like(normalized)
    positive_support = normalized > 0.0
    log_normalized[positive_support] = np.log(
        normalized[positive_support]
    )
    orientational = float(
        np.sum(
            densities[:, None]
            * basis.grid.weights[None, :]
            * normalized
            * log_normalized
        )
    )
    pair_excluded = (
        geometry.rod_pair_orientation_independent
        + geometry.angular_pair_prefactors * pair_angular
    )
    rod_rod = float(
        0.5
        * np.einsum(
            "i,ij,j->",
            densities,
            pair_excluded,
            densities,
            optimize=False,
        )
    )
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
    field_values = np.einsum(
        "a,ai->i",
        field,
        basis.basis_values[1:],
        optimize=False,
    )
    log_weights = -physical_lengths[:, None] * field_values[None, :]
    shifts = np.max(log_weights, axis=1)
    shifted = np.exp(log_weights - shifts[:, None])
    shifted_partitions = np.einsum(
        "ni,i->n",
        shifted,
        basis.grid.weights,
        optimize=False,
    )
    if np.any(shifted_partitions <= 0.0):
        raise ValueError("orientation partition factor underflowed")
    log_partitions = shifts + np.log(shifted_partitions)
    distributions = np.exp(log_weights - log_partitions[:, None])
    odf_coefficients = np.einsum(
        "ni,ai->na",
        distributions * basis.grid.weights[None, :],
        basis.basis_values,
        optimize=False,
    )
    order_parameters = odf_coefficients[:, 1] / np.sqrt(5.0)

    if not -700.0 < log_aggregate_density < 700.0:
        raise ValueError("log aggregate density is outside representable range")
    if not -700.0 < log_solvent_density < 700.0:
        raise ValueError("log solvent density is outside representable range")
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
    if actual_aggregate_density <= 0.0 or actual_molecular_density <= 0.0:
        raise ValueError("aggregate mass underflow")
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
        + 2.0
        * diameter
        * basis.onsager_eigenvalues[0]
        * length_unit**2
        * molecular_density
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
    log_distributions = np.zeros_like(free.distributions)
    positive_support = free.distributions > 0.0
    log_distributions[positive_support] = np.log(
        free.distributions[positive_support]
    )
    orientational = np.sum(
        free.distributions
        * log_distributions
        * basis.grid.weights[None, :],
        axis=1,
    )
    pair_excluded = (
        free.geometry.rod_pair_orientation_independent
        + free.geometry.angular_pair_prefactors
        * free.pair_angular_averages
    )
    rod_pair_mu = np.einsum(
        "ij,j->i",
        pair_excluded,
        densities,
        optimize=False,
    )
    meanfield_mu = (
        -free.maier_saupe_strength
        * free.maier_saupe_order_density
        * free.geometry.lengths
        * free.order_parameters
    )
    log_densities = np.full_like(densities, -np.inf)
    positive_densities = densities > 0.0
    log_densities[positive_densities] = np.log(
        densities[positive_densities]
    )
    aggregate_mu = (
        free.beta * free.stacking_energy
        + log_densities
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
        np.dot(
            densities[positive_densities],
            aggregate_mu[positive_densities],
        )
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


def _spherocylinder_phase_thermodynamics(
    root: Chapter6SpherocylinderPhaseRoot,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    solvent_diameter: float,
    maier_saupe_strength: float,
) -> Chapter6SpherocylinderThermodynamicState:
    state = root.result.state
    return evaluate_chapter6_spherocylinder_thermodynamics(
        basis=state.basis,
        lengths=state.physical_lengths,
        aggregate_densities=state.aggregate_densities,
        distributions=state.distributions,
        solvent_density=state.solvent_density,
        beta=beta,
        stacking_energy=stacking_energy,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
        maier_saupe_strength=maier_saupe_strength,
    )


def _solve_chapter6_spherocylinder_isotropic_phase(
    basis: Chapter5WLCBasis,
    length_indices: np.ndarray,
    molecular_density: float,
    solvent_reservoir_chemical_potential: float,
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    maier_saupe_strength: float,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
    scalar_seed: tuple[float, float, float] | None = None,
) -> Chapter6SpherocylinderPhaseRoot:
    if scalar_seed is None:
        mean_length_seed = min(2.0, float(len(length_indices)))
        scalar_seed = (
            -1.0,
            float(np.log(molecular_density / mean_length_seed)),
            min(float(solvent_reservoir_chemical_potential), 10.0),
        )
    root = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=length_indices,
        molecular_density=molecular_density,
        initial_field_coefficients=np.zeros(len(basis.degrees) - 1),
        initial_monomer_chemical_potential_effective=scalar_seed[0],
        initial_log_aggregate_density=scalar_seed[1],
        initial_log_solvent_density=scalar_seed[2],
        solvent_reservoir_chemical_potential=(
            solvent_reservoir_chemical_potential
        ),
        beta=beta,
        stacking_energy=stacking_energy,
        length_unit=length_unit,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
        maier_saupe_strength=maier_saupe_strength,
        tolerance=tolerance,
        max_iterations=max_iterations,
        finite_difference_step=finite_difference_step,
    )
    if not root.converged:
        raise RuntimeError("isotropic spherocylinder phase did not converge")
    if abs(root.result.state.total_order_parameter) > 1e-7:
        raise RuntimeError("isotropic spherocylinder branch was lost")
    return root


def evaluate_chapter6_spherocylinder_coexistence_point(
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
    maier_saupe_strength: float = 0.0,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
) -> Chapter6SpherocylinderCoexistenceResidual:
    """Solve one nematic and eliminate monomer chemical-potential equality."""

    nematic = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=length_indices,
        molecular_density=nematic_molecular_density,
        initial_field_coefficients=initial_nematic_field_coefficients,
        initial_monomer_chemical_potential_effective=(
            initial_nematic_monomer_chemical_potential_effective
        ),
        initial_log_aggregate_density=(
            initial_nematic_log_aggregate_density
        ),
        initial_log_solvent_density=initial_nematic_log_solvent_density,
        solvent_reservoir_chemical_potential=(
            solvent_reservoir_chemical_potential
        ),
        beta=beta,
        stacking_energy=stacking_energy,
        length_unit=length_unit,
        rod_diameter=rod_diameter,
        solvent_diameter=solvent_diameter,
        maier_saupe_strength=maier_saupe_strength,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
    )
    if not nematic.converged:
        raise RuntimeError("nematic spherocylinder phase did not converge")
    target_mu = nematic.result.monomer_chemical_potential

    seed: tuple[float, float, float] | None = None

    def evaluate_isotropic(
        density: float,
    ) -> tuple[float, Chapter6SpherocylinderPhaseRoot]:
        nonlocal seed
        root = _solve_chapter6_spherocylinder_isotropic_phase(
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
            maier_saupe_strength=maier_saupe_strength,
            tolerance=min(phase_tolerance, 1e-11),
            max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            scalar_seed=seed,
        )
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
    lower_residual, lower = evaluate_isotropic(lower_density)
    upper_residual, upper = evaluate_isotropic(upper_density)
    for _ in range(80):
        if lower_residual <= 0.0 <= upper_residual:
            break
        if lower_residual > 0.0:
            upper_density = lower_density
            upper_residual, upper = lower_residual, lower
            lower_density *= 0.5
            lower_residual, lower = evaluate_isotropic(lower_density)
        else:
            lower_density = upper_density
            lower_residual, lower = upper_residual, upper
            upper_density *= 2.0
            upper_residual, upper = evaluate_isotropic(upper_density)
    else:
        raise RuntimeError("could not bracket isotropic monomer chemical potential")

    isotropic = lower
    multiplier_residual = lower_residual
    for _ in range(100):
        midpoint_density = float(np.sqrt(lower_density * upper_density))
        midpoint_residual, midpoint = evaluate_isotropic(midpoint_density)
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

    isotropic_thermo = _spherocylinder_phase_thermodynamics(
        isotropic,
        beta,
        stacking_energy,
        rod_diameter,
        solvent_diameter,
        maier_saupe_strength,
    )
    nematic_thermo = _spherocylinder_phase_thermodynamics(
        nematic,
        beta,
        stacking_energy,
        rod_diameter,
        solvent_diameter,
        maier_saupe_strength,
    )
    solvent_residual = (
        isotropic.result.solvent_chemical_potential
        - nematic.result.solvent_chemical_potential
    )
    pressure_residual = (
        isotropic_thermo.osmotic_pressure - nematic_thermo.osmotic_pressure
    )
    vector = np.array(
        [multiplier_residual, solvent_residual, pressure_residual],
        dtype=float,
    )
    return Chapter6SpherocylinderCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_thermodynamics=isotropic_thermo,
        nematic_thermodynamics=nematic_thermo,
        isotropic_molecular_density=(
            isotropic.result.state.molecular_density
        ),
        nematic_molecular_density=nematic.result.state.molecular_density,
        monomer_chemical_potential_residual=float(multiplier_residual),
        solvent_chemical_potential_residual=float(solvent_residual),
        pressure_residual=float(pressure_residual),
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        isotropic_tail=diagnose_chapter6_spherocylinder_tail(isotropic),
        nematic_tail=diagnose_chapter6_spherocylinder_tail(nematic),
    )


def solve_chapter6_spherocylinder_coexistence(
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
    maier_saupe_strength: float = 0.0,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 60,
    coexistence_max_iterations: int = 40,
    finite_difference_step: float = 1e-5,
) -> Chapter6SpherocylinderCoexistenceRoot:
    """Solve finite-cutoff I-N coexistence on the ordered rod branch."""

    if not np.isfinite(coexistence_tolerance) or coexistence_tolerance <= 0.0:
        raise ValueError("coexistence_tolerance must be finite and positive")
    if coexistence_max_iterations < 1:
        raise ValueError("coexistence_max_iterations must be positive")

    def evaluate(
        nematic_density: float,
        isotropic_density_seed: float,
        field_seed: np.ndarray,
        mu_effective_seed: float,
        aggregate_density_seed: float,
        solvent_density_seed: float,
    ) -> Chapter6SpherocylinderCoexistenceResidual:
        point = evaluate_chapter6_spherocylinder_coexistence_point(
            basis=basis,
            length_indices=length_indices,
            nematic_molecular_density=nematic_density,
            initial_isotropic_molecular_density=isotropic_density_seed,
            initial_nematic_field_coefficients=field_seed,
            initial_nematic_monomer_chemical_potential_effective=(
                mu_effective_seed
            ),
            initial_nematic_log_aggregate_density=np.log(
                aggregate_density_seed
            ),
            initial_nematic_log_solvent_density=np.log(solvent_density_seed),
            solvent_reservoir_chemical_potential=(
                solvent_reservoir_chemical_potential
            ),
            beta=beta,
            stacking_energy=stacking_energy,
            length_unit=length_unit,
            rod_diameter=rod_diameter,
            solvent_diameter=solvent_diameter,
            maier_saupe_strength=maier_saupe_strength,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
        )
        if abs(point.nematic.result.state.total_order_parameter) <= 1e-4:
            raise RuntimeError("ordered spherocylinder branch was lost")
        return point

    current = evaluate(
        nematic_density=initial_nematic_molecular_density,
        isotropic_density_seed=initial_isotropic_molecular_density,
        field_seed=np.asarray(initial_nematic_field_coefficients, dtype=float),
        mu_effective_seed=(
            initial_nematic_monomer_chemical_potential_effective
        ),
        aggregate_density_seed=float(
            np.exp(initial_nematic_log_aggregate_density)
        ),
        solvent_density_seed=float(
            np.exp(initial_nematic_log_solvent_density)
        ),
    )
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    best = current
    bracket: tuple[
        Chapter6SpherocylinderCoexistenceResidual,
        Chapter6SpherocylinderCoexistenceResidual,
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
                    mu_effective_seed=(
                        state.monomer_chemical_potential_effective
                    ),
                    aggregate_density_seed=state.state.aggregate_density,
                    solvent_density_seed=state.state.solvent_density,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(abs(np.log(direction)))
            residual_history.append(candidate.max_abs_residual)
            if abs(candidate.pressure_residual) < abs(best.pressure_residual):
                best = candidate
            if previous.pressure_residual * candidate.pressure_residual <= 0.0:
                bracket = (previous, candidate)
                break
            previous = candidate

    if bracket is not None:
        lower, upper = sorted(
            bracket,
            key=lambda point: point.nematic_molecular_density,
        )
        for _ in range(max(60, 2 * coexistence_max_iterations)):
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
            state = seed.nematic.result
            try:
                midpoint = evaluate(
                    nematic_density=midpoint_density,
                    isotropic_density_seed=seed.isotropic_molecular_density,
                    field_seed=state.state.field_coefficients,
                    mu_effective_seed=(
                        state.monomer_chemical_potential_effective
                    ),
                    aggregate_density_seed=state.state.aggregate_density,
                    solvent_density_seed=state.state.solvent_density,
                )
            except RuntimeError:
                branch_lost = True
                break
            step_history.append(
                abs(
                    np.log(
                        upper.nematic_molecular_density
                        / lower.nematic_molecular_density
                    )
                )
            )
            residual_history.append(midpoint.max_abs_residual)
            if abs(midpoint.pressure_residual) < abs(best.pressure_residual):
                best = midpoint
            if midpoint.max_abs_residual < coexistence_tolerance:
                best = midpoint
                break
            if lower.pressure_residual * midpoint.pressure_residual <= 0.0:
                upper = midpoint
            else:
                lower = midpoint

    finite_converged = bool(
        best.nematic.converged
        and best.isotropic.converged
        and best.max_abs_residual < coexistence_tolerance
        and best.isotropic_molecular_density < best.nematic_molecular_density
    )
    if finite_converged and (
        not best.isotropic_tail.normalizable
        or not best.nematic_tail.normalizable
    ):
        status = "spherocylinder_tail_non_normalizable"
    elif finite_converged:
        status = "spherocylinder_binodal_converged"
    elif branch_lost:
        status = "spherocylinder_ordered_branch_lost"
    else:
        status = "spherocylinder_coexistence_not_converged"
    return Chapter6SpherocylinderCoexistenceRoot(
        result=best,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=finite_converged,
        status=status,
    )


def chapter6_spherocylinder_parent_composition(
    root: Chapter6SpherocylinderCoexistenceRoot,
    nematic_fraction: float,
) -> Chapter6SpherocylinderParentComposition:
    """Return the closed-parent composition on a coexistence tie line."""

    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("nematic_fraction must lie in [0, 1]")
    isotropic = root.result.isotropic.result.state
    nematic = root.result.nematic.result.state
    return Chapter6SpherocylinderParentComposition(
        nematic_fraction=fraction,
        molecular_density=float(
            (1.0 - fraction) * isotropic.molecular_density
            + fraction * nematic.molecular_density
        ),
        solvent_density=float(
            (1.0 - fraction) * isotropic.solvent_density
            + fraction * nematic.solvent_density
        ),
        aggregate_densities=(
            (1.0 - fraction) * isotropic.aggregate_densities
            + fraction * nematic.aggregate_densities
        ),
    )


def _chapter6_relative_change(left: float, right: float) -> float:
    return abs(left - right) / max(abs(left), abs(right), 1e-12)


def scan_chapter6_spherocylinder_refinement(
    solvent_reservoir_chemical_potentials: tuple[float, ...],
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
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 60,
    coexistence_max_iterations: int = 40,
    finite_difference_step: float = 1e-5,
) -> Chapter6SpherocylinderRefinementScan:
    """Continue coexistence across solvent, modal, and length axes."""

    if (
        not solvent_reservoir_chemical_potentials
        or not maximum_degrees
        or not length_cutoffs
    ):
        raise ValueError("all refinement axes must be nonempty")
    solvent_values = tuple(
        float(value) for value in solvent_reservoir_chemical_potentials
    )
    if any(not np.isfinite(value) for value in solvent_values):
        raise ValueError("solvent chemical potentials must be finite")
    if any(value < 2 or value % 2 for value in maximum_degrees):
        raise ValueError("maximum degrees must be positive and even")
    if any(value < 1 for value in length_cutoffs):
        raise ValueError("length cutoffs must be positive")

    points: list[Chapter6SpherocylinderRefinementPoint] = []
    previous_solvent: dict[
        tuple[int, int], Chapter6SpherocylinderRefinementPoint
    ] = {}
    for solvent_mu in solvent_values:
        current_solvent: dict[
            tuple[int, int], Chapter6SpherocylinderRefinementPoint
        ] = {}
        for degree_index, maximum_degree in enumerate(maximum_degrees):
            basis = even_legendre_wlc_basis(
                maximum_degree=maximum_degree,
                quadrature_points=quadrature_points,
            )
            previous_length: Chapter6SpherocylinderRefinementPoint | None = None
            for length_cutoff in length_cutoffs:
                seed = previous_solvent.get((maximum_degree, length_cutoff))
                if seed is None and degree_index > 0:
                    seed = current_solvent.get(
                        (maximum_degrees[degree_index - 1], length_cutoff)
                    )
                length_seed = False
                if seed is None:
                    seed = previous_length
                    length_seed = seed is not None

                mode_count = len(basis.degrees) - 1
                field_seed = np.zeros(mode_count, dtype=float)
                initial_modes = np.array(
                    [-0.7, -0.05, -0.008, -0.001],
                    dtype=float,
                )
                field_seed[: min(mode_count, len(initial_modes))] = (
                    initial_modes[: min(mode_count, len(initial_modes))]
                )
                isotropic_seed = initial_isotropic_molecular_density
                nematic_seed = initial_nematic_molecular_density
                mu_effective_seed = -0.7
                aggregate_seed = max(nematic_seed / 3.5, 1e-12)
                solvent_seed = float(np.exp(np.clip(solvent_mu, -100.0, 20.0)))
                if seed is not None:
                    result = seed.root.result
                    state = result.nematic.result.state
                    old_field = state.field_coefficients
                    field_seed[: min(mode_count, len(old_field))] = old_field[
                        : min(mode_count, len(old_field))
                    ]
                    isotropic_seed = result.isotropic_molecular_density
                    nematic_seed = result.nematic_molecular_density
                    mu_effective_seed = (
                        result.nematic.result.monomer_chemical_potential_effective
                    )
                    if length_seed:
                        mu_effective_seed = min(
                            mu_effective_seed,
                            float(np.min(state.field_values)) - 0.05,
                        )
                    aggregate_seed = state.aggregate_density
                    solvent_seed = state.solvent_density

                root = solve_chapter6_spherocylinder_coexistence(
                    basis=basis,
                    length_indices=np.arange(1, length_cutoff + 1, dtype=float),
                    initial_isotropic_molecular_density=isotropic_seed,
                    initial_nematic_molecular_density=nematic_seed,
                    initial_nematic_field_coefficients=field_seed,
                    initial_nematic_monomer_chemical_potential_effective=(
                        mu_effective_seed
                    ),
                    initial_nematic_log_aggregate_density=np.log(aggregate_seed),
                    initial_nematic_log_solvent_density=np.log(solvent_seed),
                    solvent_reservoir_chemical_potential=solvent_mu,
                    beta=beta,
                    stacking_energy=stacking_energy,
                    length_unit=length_unit,
                    rod_diameter=rod_diameter,
                    solvent_diameter=solvent_diameter,
                    maier_saupe_strength=maier_saupe_strength,
                    phase_tolerance=phase_tolerance,
                    coexistence_tolerance=coexistence_tolerance,
                    phase_max_iterations=phase_max_iterations,
                    coexistence_max_iterations=coexistence_max_iterations,
                    finite_difference_step=finite_difference_step,
                )
                result = root.result
                isotropic = result.isotropic.result.state
                nematic = result.nematic.result.state
                point = Chapter6SpherocylinderRefinementPoint(
                    solvent_reservoir_chemical_potential=solvent_mu,
                    maximum_degree=int(maximum_degree),
                    length_cutoff=int(length_cutoff),
                    root=root,
                    isotropic_mean_length=isotropic.mean_length,
                    nematic_mean_length=nematic.mean_length,
                    isotropic_solvent_density=isotropic.solvent_density,
                    nematic_solvent_density=nematic.solvent_density,
                    terminal_molecular_weight=(
                        nematic.terminal_molecular_weight
                    ),
                    tail_exponent=result.nematic_tail.tail_exponent,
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
                current_solvent[(maximum_degree, length_cutoff)] = point
                previous_length = point
        previous_solvent = current_solvent

    finite_roots = all(point.root.converged for point in points)
    tails = all(
        point.root.result.isotropic_tail.normalizable
        and point.root.result.nematic_tail.normalizable
        for point in points
    )
    length_converged = len(length_cutoffs) >= 2
    if length_converged:
        for solvent_mu in solvent_values:
            selected = [
                point
                for point in points
                if point.solvent_reservoir_chemical_potential == solvent_mu
                and point.maximum_degree == maximum_degrees[-1]
            ]
            left, right = selected[-2:]
            changes = (
                _chapter6_relative_change(
                    left.root.result.isotropic_molecular_density,
                    right.root.result.isotropic_molecular_density,
                ),
                _chapter6_relative_change(
                    left.root.result.nematic_molecular_density,
                    right.root.result.nematic_molecular_density,
                ),
                _chapter6_relative_change(
                    left.isotropic_mean_length,
                    right.isotropic_mean_length,
                ),
                _chapter6_relative_change(
                    left.nematic_mean_length,
                    right.nematic_mean_length,
                ),
                _chapter6_relative_change(
                    left.isotropic_solvent_density,
                    right.isotropic_solvent_density,
                ),
                _chapter6_relative_change(
                    left.nematic_solvent_density,
                    right.nematic_solvent_density,
                ),
            )
            length_converged = bool(
                length_converged
                and right.terminal_molecular_weight < 1e-4
                and max(changes) < 1e-3
            )

    modal_converged = len(maximum_degrees) >= 2
    if modal_converged:
        for solvent_mu in solvent_values:
            selected = [
                point
                for point in points
                if point.solvent_reservoir_chemical_potential == solvent_mu
                and point.length_cutoff == length_cutoffs[-1]
                and point.maximum_degree in maximum_degrees[-2:]
            ]
            left, right = selected
            changes = (
                _chapter6_relative_change(
                    left.root.result.isotropic_molecular_density,
                    right.root.result.isotropic_molecular_density,
                ),
                _chapter6_relative_change(
                    left.root.result.nematic_molecular_density,
                    right.root.result.nematic_molecular_density,
                ),
                _chapter6_relative_change(
                    left.isotropic_mean_length,
                    right.isotropic_mean_length,
                ),
                _chapter6_relative_change(
                    left.nematic_mean_length,
                    right.nematic_mean_length,
                ),
                _chapter6_relative_change(
                    left.isotropic_solvent_density,
                    right.isotropic_solvent_density,
                ),
                _chapter6_relative_change(
                    left.nematic_solvent_density,
                    right.nematic_solvent_density,
                ),
            )
            modal_converged = bool(
                modal_converged and max(changes) < 1e-3
            )

    if not finite_roots:
        status = "spherocylinder_coexistence_not_converged"
    elif not tails:
        status = "spherocylinder_tail_non_normalizable"
    elif not length_converged:
        status = "spherocylinder_length_cutoff_not_converged"
    elif not modal_converged:
        status = "spherocylinder_modal_cutoff_not_converged"
    else:
        status = "spherocylinder_binodal_converged"
    return Chapter6SpherocylinderRefinementScan(
        points=tuple(points),
        finite_roots_converged=finite_roots,
        tails_normalizable=tails,
        length_cutoff_converged=length_converged,
        modal_cutoff_converged=modal_converged,
        status=status,
    )

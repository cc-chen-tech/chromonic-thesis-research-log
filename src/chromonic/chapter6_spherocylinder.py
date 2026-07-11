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

"""Finite-packing rigid boundary layer for the Chapter 6 WLC solvent model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.finite_density import (
    parsons_lee_scale,
    parsons_lee_scale_derivative,
)


@dataclass(frozen=True)
class Chapter6WLCParsonsLeeGeometry:
    """Moment geometry for one-fluid spherocylinder Parsons-Lee scaling."""

    length_unit: float
    rod_diameter: float
    solvent_diameter: float
    angular_excluded_scale: float
    rod_length_pair_coefficient: float
    rod_end_pair_coefficient: float
    rod_solvent_length_coefficient: float
    rod_solvent_constant: float
    solvent_pair_excluded: float
    molecular_packing_volume: float
    aggregate_packing_volume: float
    solvent_packing_volume: float


@dataclass(frozen=True)
class Chapter6WLCParsonsLeeHardCoreState:
    """Derivative-consistent ``G(eta) E_2`` hard-core ledger."""

    geometry: Chapter6WLCParsonsLeeGeometry
    molecular_density: float
    aggregate_density: float
    solvent_density: float
    packing_fraction: float
    parsons_lee_scale: float
    parsons_lee_scale_derivative: float
    second_virial_free_energy_density: float
    free_energy_density: float
    molecular_chemical_potential: float
    aggregate_chemical_potential: float
    solvent_chemical_potential: float
    osmotic_pressure: float


@dataclass(frozen=True)
class Chapter6WLCParsonsLeeRigidAsymptote:
    """Gas/dense limiting constants of the one-fluid Parsons-Lee closure."""

    beta: float
    stacking_energy: float
    solvent_reservoir_chemical_potential: float
    maier_saupe_strength: float
    length_unit: float
    rod_diameter: float
    solvent_diameter: float
    geometry: Chapter6WLCParsonsLeeGeometry
    isotropic_molecular_density: float
    isotropic_aggregate_density: float
    isotropic_solvent_density: float
    isotropic_geometric_ratio: float
    isotropic_mean_length: float
    isotropic_packing_fraction: float
    isotropic_osmotic_pressure: float
    isotropic_monomer_chemical_potential: float
    isotropic_residual_vector: np.ndarray
    max_abs_isotropic_residual: float
    close_packing_molecular_density: float
    dense_monomer_chemical_potential: float
    required_dense_hard_core_pressure: float
    base_localization_amplitude: float
    dense_pressure_coefficient: float
    free_volume_amplitude: float
    localization_amplitude: float
    order_defect_amplitude: float
    modal_scale_amplitude: float
    log_mean_length_amplitude: float
    solvent_log_depletion_amplitude: float
    status: str


@dataclass(frozen=True)
class Chapter6WLCParsonsLeeDenseScaling:
    """Formal near-close-packed prediction at one persistence length."""

    persistence_length: float
    free_volume_fraction: float
    packing_fraction: float
    molecular_density: float
    localization_parameter: float
    order_parameter: float
    order_parameter_defect: float
    modal_scale: float
    leading_log_mean_length: float
    nematic_solvent_log_density: float
    nematic_solvent_density: float
    hard_core_osmotic_pressure: float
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


def chapter6_wlc_parsons_lee_geometry(
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
) -> Chapter6WLCParsonsLeeGeometry:
    """Return occupied-volume and excluded-volume moment coefficients."""

    length_unit = _positive(length_unit, "length_unit")
    diameter = _positive(rod_diameter, "rod_diameter")
    solvent_diameter = _nonnegative(
        solvent_diameter,
        "solvent_diameter",
    )
    summed_diameter = diameter + solvent_diameter
    return Chapter6WLCParsonsLeeGeometry(
        length_unit=length_unit,
        rod_diameter=diameter,
        solvent_diameter=solvent_diameter,
        angular_excluded_scale=float(diameter * length_unit**2),
        rod_length_pair_coefficient=float(np.pi * diameter**2 * length_unit),
        rod_end_pair_coefficient=float(2.0 * np.pi * diameter**3 / 3.0),
        rod_solvent_length_coefficient=float(
            np.pi * summed_diameter**2 * length_unit / 4.0
        ),
        rod_solvent_constant=float(np.pi * summed_diameter**3 / 6.0),
        solvent_pair_excluded=float(4.0 * np.pi * solvent_diameter**3 / 3.0),
        molecular_packing_volume=float(np.pi * diameter**2 * length_unit / 4.0),
        aggregate_packing_volume=float(np.pi * diameter**3 / 6.0),
        solvent_packing_volume=float(np.pi * solvent_diameter**3 / 6.0),
    )


def evaluate_chapter6_wlc_parsons_lee_hard_core(
    geometry: Chapter6WLCParsonsLeeGeometry,
    molecular_density: float,
    aggregate_density: float,
    solvent_density: float,
) -> Chapter6WLCParsonsLeeHardCoreState:
    """Evaluate the isotropic one-fluid hard-core free energy and derivatives."""

    density = _nonnegative(molecular_density, "molecular_density")
    aggregate = _nonnegative(aggregate_density, "aggregate_density")
    solvent = _nonnegative(solvent_density, "solvent_density")
    eta = float(
        geometry.molecular_packing_volume * density
        + geometry.aggregate_packing_volume * aggregate
        + geometry.solvent_packing_volume * solvent
    )
    scale = parsons_lee_scale(eta)
    derivative = parsons_lee_scale_derivative(eta)
    second_virial = float(
        0.25 * np.pi * geometry.angular_excluded_scale * density**2
        + geometry.rod_length_pair_coefficient * density * aggregate
        + geometry.rod_end_pair_coefficient * aggregate**2
        + solvent
        * (
            geometry.rod_solvent_length_coefficient * density
            + geometry.rod_solvent_constant * aggregate
        )
        + 0.5 * geometry.solvent_pair_excluded * solvent**2
    )
    direct_molecular = (
        0.5 * np.pi * geometry.angular_excluded_scale * density
        + geometry.rod_length_pair_coefficient * aggregate
        + geometry.rod_solvent_length_coefficient * solvent
    )
    direct_aggregate = (
        geometry.rod_length_pair_coefficient * density
        + 2.0 * geometry.rod_end_pair_coefficient * aggregate
        + geometry.rod_solvent_constant * solvent
    )
    direct_solvent = (
        geometry.rod_solvent_length_coefficient * density
        + geometry.rod_solvent_constant * aggregate
        + geometry.solvent_pair_excluded * solvent
    )
    free = float(scale * second_virial)
    molecular_mu = float(
        scale * direct_molecular
        + derivative
        * second_virial
        * geometry.molecular_packing_volume
    )
    aggregate_mu = float(
        scale * direct_aggregate
        + derivative
        * second_virial
        * geometry.aggregate_packing_volume
    )
    solvent_mu = float(
        scale * direct_solvent
        + derivative * second_virial * geometry.solvent_packing_volume
    )
    pressure = float((scale + eta * derivative) * second_virial)
    return Chapter6WLCParsonsLeeHardCoreState(
        geometry=geometry,
        molecular_density=density,
        aggregate_density=aggregate,
        solvent_density=solvent,
        packing_fraction=eta,
        parsons_lee_scale=scale,
        parsons_lee_scale_derivative=derivative,
        second_virial_free_energy_density=second_virial,
        free_energy_density=free,
        molecular_chemical_potential=molecular_mu,
        aggregate_chemical_potential=aggregate_mu,
        solvent_chemical_potential=solvent_mu,
        osmotic_pressure=pressure,
    )


def _solve_isotropic_root(evaluate, solvent_mu: float) -> tuple[np.ndarray, np.ndarray]:
    solvent_seed = float(np.clip(solvent_mu, -50.0, 50.0))
    seeds = (
        np.array([np.log(5.0), 0.5, solvent_seed]),
        np.array([np.log(0.5), -0.5, solvent_seed]),
        np.array([np.log(0.01), -4.0, solvent_seed]),
        np.array([np.log(1e-3), -6.0, solvent_seed]),
    )
    best_vector = None
    best_residual = None
    for seed in seeds:
        vector = seed.copy()
        try:
            residual = evaluate(vector)
        except ValueError:
            continue
        for _ in range(120):
            norm = float(np.max(np.abs(residual)))
            if norm < 1e-12:
                break
            jacobian = np.empty((3, 3), dtype=float)
            valid_jacobian = True
            for index in range(3):
                step = 1e-6 * max(1.0, abs(vector[index]))
                plus = vector.copy()
                minus = vector.copy()
                plus[index] += step
                minus[index] -= step
                try:
                    jacobian[:, index] = (
                        evaluate(plus) - evaluate(minus)
                    ) / (2.0 * step)
                except ValueError:
                    valid_jacobian = False
                    break
            if not valid_jacobian:
                break
            delta = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
            if np.any(~np.isfinite(delta)):
                break
            accepted = False
            damping = 1.0
            for _ in range(30):
                candidate_vector = vector + damping * delta
                try:
                    candidate = evaluate(candidate_vector)
                except ValueError:
                    damping *= 0.5
                    continue
                if np.max(np.abs(candidate)) < norm:
                    vector = candidate_vector
                    residual = candidate
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                break
        if best_residual is None or np.max(np.abs(residual)) < np.max(
            np.abs(best_residual)
        ):
            best_vector = vector
            best_residual = residual
    if best_residual is None or np.max(np.abs(best_residual)) >= 1e-10:
        raise RuntimeError("Parsons-Lee isotropic limiting root did not converge")
    assert best_vector is not None
    return best_vector, best_residual


def solve_chapter6_wlc_parsons_lee_rigid_asymptote(
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    solvent_reservoir_chemical_potential: float,
    maier_saupe_strength: float,
) -> Chapter6WLCParsonsLeeRigidAsymptote:
    """Solve the gas/dense limiting state of the one-fluid PL closure."""

    beta = _positive(beta, "beta")
    stacking_energy = float(stacking_energy)
    solvent_mu = float(solvent_reservoir_chemical_potential)
    strength = _nonnegative(maier_saupe_strength, "maier_saupe_strength")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(solvent_mu):
        raise ValueError(
            "solvent_reservoir_chemical_potential must be finite"
        )
    geometry = chapter6_wlc_parsons_lee_geometry(
        length_unit,
        rod_diameter,
        solvent_diameter,
    )
    close_density = 1.0 / geometry.molecular_packing_volume

    def residual(vector: np.ndarray) -> np.ndarray:
        log_density, logit_ratio, log_solvent = vector
        density = float(np.exp(log_density))
        solvent = float(np.exp(log_solvent))
        log_ratio = float(-np.logaddexp(0.0, -logit_ratio))
        log_one_minus = float(-np.logaddexp(0.0, logit_ratio))
        ratio = float(np.exp(log_ratio))
        aggregate = density * float(np.exp(log_one_minus))
        hard = evaluate_chapter6_wlc_parsons_lee_hard_core(
            geometry,
            density,
            aggregate,
            solvent,
        )
        mass_action = (
            log_density
            + 2.0 * log_one_minus
            - log_ratio
            + beta * stacking_energy
            + hard.aggregate_chemical_potential
        )
        physical_mu = log_ratio + hard.molecular_chemical_potential
        solvent_residual = (
            log_solvent
            + hard.solvent_chemical_potential
            - solvent_mu
        )
        pressure = aggregate + solvent + hard.osmotic_pressure
        dense_mu = (
            geometry.molecular_packing_volume * pressure
            - 0.5
            * strength
            * geometry.length_unit**2
            * close_density
        )
        return np.array(
            [mass_action, solvent_residual, physical_mu - dense_mu],
            dtype=float,
        )

    vector, root_residual = _solve_isotropic_root(residual, solvent_mu)
    density = float(np.exp(vector[0]))
    ratio = float(np.exp(-np.logaddexp(0.0, -vector[1])))
    aggregate = density * (1.0 - ratio)
    solvent = float(np.exp(vector[2]))
    hard = evaluate_chapter6_wlc_parsons_lee_hard_core(
        geometry,
        density,
        aggregate,
        solvent,
    )
    pressure = float(aggregate + solvent + hard.osmotic_pressure)
    physical_mu = float(np.log(ratio) + hard.molecular_chemical_potential)
    dense_mu = float(
        geometry.molecular_packing_volume * pressure
        - 0.5
        * strength
        * geometry.length_unit**2
        * close_density
    )
    required_hard_pressure = float(
        pressure
        + 0.5
        * strength
        * geometry.length_unit**2
        * close_density**2
    )
    base_localization = float(
        (
            geometry.angular_excluded_scale
            * close_density
            * np.sqrt(np.pi)
            / 4.0
        )
        ** (2.0 / 3.0)
    )
    pressure_coefficient = float(
        geometry.angular_excluded_scale
        * close_density**2
        * np.sqrt(np.pi)
        / (2.0 * np.sqrt(2.0) * np.sqrt(base_localization))
    )
    free_volume = float(
        (pressure_coefficient / required_hard_pressure) ** (3.0 / 7.0)
    )
    localization = float(
        base_localization * free_volume ** (-4.0 / 3.0)
    )
    log_mean = float(
        geometry.rod_length_pair_coefficient
        * close_density
        / (8.0 * free_volume**2)
    )
    solvent_depletion = float(
        geometry.rod_solvent_length_coefficient
        * close_density
        / (4.0 * free_volume**2)
    )
    return Chapter6WLCParsonsLeeRigidAsymptote(
        beta=beta,
        stacking_energy=stacking_energy,
        solvent_reservoir_chemical_potential=solvent_mu,
        maier_saupe_strength=strength,
        length_unit=geometry.length_unit,
        rod_diameter=geometry.rod_diameter,
        solvent_diameter=geometry.solvent_diameter,
        geometry=geometry,
        isotropic_molecular_density=density,
        isotropic_aggregate_density=float(aggregate),
        isotropic_solvent_density=solvent,
        isotropic_geometric_ratio=ratio,
        isotropic_mean_length=float(1.0 / (1.0 - ratio)),
        isotropic_packing_fraction=hard.packing_fraction,
        isotropic_osmotic_pressure=pressure,
        isotropic_monomer_chemical_potential=physical_mu,
        isotropic_residual_vector=root_residual.copy(),
        max_abs_isotropic_residual=float(
            np.max(np.abs(root_residual))
        ),
        close_packing_molecular_density=float(close_density),
        dense_monomer_chemical_potential=dense_mu,
        required_dense_hard_core_pressure=required_hard_pressure,
        base_localization_amplitude=base_localization,
        dense_pressure_coefficient=pressure_coefficient,
        free_volume_amplitude=free_volume,
        localization_amplitude=localization,
        order_defect_amplitude=float(3.0 / (2.0 * localization)),
        modal_scale_amplitude=float(np.sqrt(localization)),
        log_mean_length_amplitude=log_mean,
        solvent_log_depletion_amplitude=solvent_depletion,
        status="parsons_lee_close_packing_boundary_layer",
    )


def evaluate_chapter6_wlc_parsons_lee_dense_scaling(
    asymptote: Chapter6WLCParsonsLeeRigidAsymptote,
    persistence_length: float,
) -> Chapter6WLCParsonsLeeDenseScaling:
    """Evaluate the formal near-close-packed WLC boundary-layer powers."""

    persistence = _positive(persistence_length, "persistence_length")
    free_volume = (
        asymptote.free_volume_amplitude
        * persistence ** (-1.0 / 7.0)
    )
    if free_volume >= 1.0:
        raise ValueError(
            "persistence_length is outside the close-packing boundary layer"
        )
    packing = 1.0 - free_volume
    density = asymptote.close_packing_molecular_density * packing
    localization = (
        asymptote.localization_amplitude
        * persistence ** (6.0 / 7.0)
    )
    order_defect = (
        asymptote.order_defect_amplitude
        * persistence ** (-6.0 / 7.0)
    )
    modal_scale = (
        asymptote.modal_scale_amplitude
        * persistence ** (3.0 / 7.0)
    )
    leading_log_mean = (
        asymptote.log_mean_length_amplitude
        * persistence ** (2.0 / 7.0)
    )
    solvent_log = float(
        asymptote.solvent_reservoir_chemical_potential
        - asymptote.solvent_log_depletion_amplitude
        * persistence ** (2.0 / 7.0)
    )
    return Chapter6WLCParsonsLeeDenseScaling(
        persistence_length=persistence,
        free_volume_fraction=float(free_volume),
        packing_fraction=float(packing),
        molecular_density=float(density),
        localization_parameter=float(localization),
        order_parameter=float(1.0 - order_defect),
        order_parameter_defect=float(order_defect),
        modal_scale=float(modal_scale),
        leading_log_mean_length=float(leading_log_mean),
        nematic_solvent_log_density=solvent_log,
        nematic_solvent_density=float(
            np.exp(np.clip(solvent_log, -745.0, 700.0))
        ),
        hard_core_osmotic_pressure=(
            asymptote.required_dense_hard_core_pressure
        ),
        status=asymptote.status,
    )

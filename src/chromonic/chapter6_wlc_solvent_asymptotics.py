"""High-persistence asymptotics for the explicit-solvent Chapter 6 WLC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chapter6WLCSolventRigidAsymptote:
    """Solvent-renormalized constants of the singular rigid boundary layer."""

    beta: float
    stacking_energy: float
    length_unit: float
    rod_diameter: float
    solvent_diameter: float
    solvent_reservoir_chemical_potential: float
    stacking_prefactor: float
    angular_excluded_scale: float
    rod_solvent_length_coefficient: float
    rod_solvent_constant: float
    rod_end_pair_coefficient: float
    solvent_pair_excluded: float
    isotropic_molecular_density: float
    isotropic_aggregate_density: float
    isotropic_solvent_density: float
    isotropic_geometric_ratio: float
    isotropic_mean_length: float
    isotropic_osmotic_pressure: float
    isotropic_residual_vector: np.ndarray
    max_abs_isotropic_residual: float
    nematic_density_amplitude: float
    localization_amplitude: float
    curvature_amplitude: float
    mean_length_amplitude: float
    tail_gap_amplitude: float
    order_defect_amplitude: float
    modal_scale_amplitude: float
    solvent_expulsion_amplitude: float
    chain_length_stretched_exponential_amplitude: float
    aggregate_density_amplitude: float
    rod_length_pair_pressure_amplitude: float
    rod_end_pair_pressure_amplitude: float


@dataclass(frozen=True)
class Chapter6WLCSolventRigidScaling:
    """Leading WLC-solvent rigid-boundary-layer prediction at one ``l_p``."""

    persistence_length: float
    isotropic_molecular_density: float
    isotropic_solvent_density: float
    nematic_molecular_density: float
    nematic_aggregate_density: float
    nematic_mean_length: float
    tail_gap: float
    order_parameter: float
    order_parameter_defect: float
    localization_parameter: float
    pole_curvature: float
    modal_scale: float
    nematic_solvent_log_density: float
    nematic_solvent_density: float
    rod_length_pair_pressure: float
    rod_end_pair_pressure: float
    rod_solvent_pressure: float
    maier_saupe_pressure_power: float


@dataclass(frozen=True)
class Chapter6WLCSolventMeanFieldBranch:
    """One root-resolved high-persistence mean-field branch."""

    density_amplitude: float
    pressure_slope: float
    scaled_inverse_compressibility: float
    localization_amplitude: float
    mean_length_amplitude: float
    tail_gap_amplitude: float
    stretched_exponential_amplitude: float
    order_defect_amplitude: float
    solvent_expulsion_amplitude: float
    monomer_chemical_potential_amplitude: float
    mechanically_stable: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSolventMeanFieldBranchScaling:
    """Finite-persistence leading prediction on one mean-field branch."""

    persistence_length: float
    scaled_maier_saupe_strength: float
    branch_index: int
    nematic_molecular_density: float
    nematic_mean_length: float
    tail_gap: float
    order_parameter: float
    order_parameter_defect: float
    physical_monomer_chemical_potential: float
    nematic_solvent_log_density: float
    nematic_solvent_density: float
    mechanically_stable: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCSolventMeanFieldCrossover:
    """Leading pressure-root topology for ``U=Uhat l_p^(-2/5)``."""

    scaled_maier_saupe_strength: float
    critical_scaled_maier_saupe_strength: float
    pressure_coefficient: float
    turning_density_amplitude: float
    maximum_pressure: float
    density_amplitudes: tuple[float, ...]
    branches: tuple[Chapter6WLCSolventMeanFieldBranch, ...]
    branch_exists: bool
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


def _isotropic_residual(
    vector: np.ndarray,
    *,
    beta_stacking: float,
    angular_scale: float,
    rod_diameter: float,
    length_unit: float,
    rod_end_pair_coefficient: float,
    rod_solvent_length_coefficient: float,
    rod_solvent_constant: float,
    solvent_pair_excluded: float,
    solvent_reservoir_chemical_potential: float,
) -> np.ndarray:
    log_density, logit_ratio, log_solvent = vector
    density = float(np.exp(log_density))
    solvent_density = float(np.exp(log_solvent))
    log_ratio = float(-np.logaddexp(0.0, -logit_ratio))
    log_one_minus_ratio = float(-np.logaddexp(0.0, logit_ratio))
    ratio = float(np.exp(log_ratio))
    one_minus_ratio = float(np.exp(log_one_minus_ratio))
    aggregate_density = density * one_minus_ratio
    log_prefactor = log_density + 2.0 * log_one_minus_ratio - log_ratio
    mass_action = (
        log_prefactor
        + beta_stacking
        + np.pi * rod_diameter**2 * length_unit * density
        + rod_end_pair_coefficient * aggregate_density
        + rod_solvent_constant * solvent_density
    )
    physical_monomer = (
        log_ratio
        + 0.5 * np.pi * angular_scale * density
        + np.pi * rod_diameter**2 * length_unit * aggregate_density
        + rod_solvent_length_coefficient * solvent_density
    )
    solvent = (
        log_solvent
        + solvent_pair_excluded * solvent_density
        + rod_solvent_length_coefficient * density
        + rod_solvent_constant * aggregate_density
        - solvent_reservoir_chemical_potential
    )
    return np.array([mass_action, physical_monomer, solvent], dtype=float)


def _solve_isotropic_vector(
    evaluate,
    angular_scale: float,
    solvent_reservoir_chemical_potential: float,
) -> tuple[np.ndarray, np.ndarray]:
    density_seed = max(1.0, angular_scale**-0.5)
    seeds = (
        np.array(
            [
                np.log(density_seed),
                0.0,
                np.clip(solvent_reservoir_chemical_potential, -50.0, 50.0),
            ]
        ),
        np.array(
            [
                np.log(0.25 * density_seed),
                -1.0,
                np.clip(solvent_reservoir_chemical_potential, -50.0, 50.0),
            ]
        ),
        np.array(
            [
                np.log(2.0 * density_seed),
                1.0,
                np.clip(solvent_reservoir_chemical_potential, -50.0, 50.0),
            ]
        ),
    )
    best_vector = seeds[0]
    best_residual = evaluate(best_vector)
    for seed in seeds:
        vector = seed.copy()
        residual = evaluate(vector)
        for _ in range(100):
            norm = float(np.max(np.abs(residual)))
            if norm < 1e-12:
                break
            jacobian = np.empty((3, 3), dtype=float)
            for index in range(3):
                step = 1e-6 * max(1.0, abs(vector[index]))
                plus = vector.copy()
                minus = vector.copy()
                plus[index] += step
                minus[index] -= step
                jacobian[:, index] = (evaluate(plus) - evaluate(minus)) / (2.0 * step)
            delta = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
            if np.any(~np.isfinite(delta)):
                break
            accepted = False
            damping = 1.0
            for _ in range(30):
                candidate_vector = vector + damping * delta
                if np.any(np.abs(candidate_vector[[0, 2]]) > 700.0):
                    damping *= 0.5
                    continue
                candidate = evaluate(candidate_vector)
                if np.max(np.abs(candidate)) < norm:
                    vector = candidate_vector
                    residual = candidate
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                break
        if np.max(np.abs(residual)) < np.max(np.abs(best_residual)):
            best_vector = vector
            best_residual = residual
    if np.max(np.abs(best_residual)) >= 1e-10:
        raise RuntimeError("WLC-solvent isotropic asymptotic root did not converge")
    return best_vector, best_residual


def solve_chapter6_wlc_solvent_rigid_asymptote(
    beta: float,
    stacking_energy: float,
    length_unit: float,
    rod_diameter: float,
    solvent_diameter: float,
    solvent_reservoir_chemical_potential: float,
) -> Chapter6WLCSolventRigidAsymptote:
    """Solve the explicit-solvent isotropic limit and rigid prefactors."""

    beta = _positive(beta, "beta")
    length_unit = _positive(length_unit, "length_unit")
    diameter = _positive(rod_diameter, "rod_diameter")
    solvent_diameter = _nonnegative(
        solvent_diameter,
        "solvent_diameter",
    )
    stacking_energy = float(stacking_energy)
    solvent_mu = float(solvent_reservoir_chemical_potential)
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(solvent_mu):
        raise ValueError("solvent_reservoir_chemical_potential must be finite")

    beta_stacking = beta * stacking_energy
    angular_scale = diameter * length_unit**2
    summed_diameter = diameter + solvent_diameter
    cross_length = np.pi * summed_diameter**2 * length_unit / 4.0
    cross_constant = np.pi * summed_diameter**3 / 6.0
    rod_end = 4.0 * np.pi * diameter**3 / 3.0
    solvent_pair = 4.0 * np.pi * solvent_diameter**3 / 3.0

    def evaluate(vector: np.ndarray) -> np.ndarray:
        return _isotropic_residual(
            vector,
            beta_stacking=beta_stacking,
            angular_scale=angular_scale,
            rod_diameter=diameter,
            length_unit=length_unit,
            rod_end_pair_coefficient=rod_end,
            rod_solvent_length_coefficient=cross_length,
            rod_solvent_constant=cross_constant,
            solvent_pair_excluded=solvent_pair,
            solvent_reservoir_chemical_potential=solvent_mu,
        )

    vector, residual = _solve_isotropic_vector(
        evaluate,
        angular_scale=angular_scale,
        solvent_reservoir_chemical_potential=solvent_mu,
    )
    density = float(np.exp(vector[0]))
    ratio = float(np.exp(-np.logaddexp(0.0, -vector[1])))
    aggregate_density = density * (1.0 - ratio)
    solvent_density = float(np.exp(vector[2]))
    pressure = float(
        aggregate_density
        + solvent_density
        + 0.25 * np.pi * angular_scale * density**2
        + np.pi * diameter**2 * length_unit * density * aggregate_density
        + 2.0 * np.pi * diameter**3 * aggregate_density**2 / 3.0
        + solvent_density
        * (cross_length * density + cross_constant * aggregate_density)
        + 0.5 * solvent_pair * solvent_density**2
    )
    prefactor = float(np.exp(-beta_stacking))
    density_amplitude = float(
        (
            np.sqrt(2.0)
            * pressure
            / (angular_scale ** (2.0 / 3.0) * np.pi ** (1.0 / 3.0))
        )
        ** (3.0 / 5.0)
    )
    localization = float(
        (angular_scale * density_amplitude * np.sqrt(np.pi)) ** (2.0 / 3.0)
    )
    curvature = float(
        (angular_scale * density_amplitude * np.sqrt(np.pi)) ** (4.0 / 3.0)
    )
    mean_length = float(np.sqrt(pressure / (np.sqrt(2.0) * prefactor)))
    aggregate_amplitude = density_amplitude / mean_length
    stretched_exponential = float(
        0.5 * np.pi * diameter**2 * length_unit * density_amplitude
    )
    length_pair_amplitude = float(
        np.pi * diameter**2 * length_unit * density_amplitude * aggregate_amplitude
    )
    end_pair_amplitude = float(2.0 * np.pi * diameter**3 * aggregate_amplitude**2 / 3.0)
    return Chapter6WLCSolventRigidAsymptote(
        beta=beta,
        stacking_energy=stacking_energy,
        length_unit=length_unit,
        rod_diameter=diameter,
        solvent_diameter=solvent_diameter,
        solvent_reservoir_chemical_potential=solvent_mu,
        stacking_prefactor=prefactor,
        angular_excluded_scale=angular_scale,
        rod_solvent_length_coefficient=float(cross_length),
        rod_solvent_constant=float(cross_constant),
        rod_end_pair_coefficient=float(rod_end),
        solvent_pair_excluded=float(solvent_pair),
        isotropic_molecular_density=density,
        isotropic_aggregate_density=float(aggregate_density),
        isotropic_solvent_density=solvent_density,
        isotropic_geometric_ratio=ratio,
        isotropic_mean_length=float(1.0 / (1.0 - ratio)),
        isotropic_osmotic_pressure=pressure,
        isotropic_residual_vector=residual.copy(),
        max_abs_isotropic_residual=float(np.max(np.abs(residual))),
        nematic_density_amplitude=density_amplitude,
        localization_amplitude=localization,
        curvature_amplitude=curvature,
        mean_length_amplitude=mean_length,
        tail_gap_amplitude=float(1.0 / mean_length),
        order_defect_amplitude=float(3.0 / (2.0 * localization)),
        modal_scale_amplitude=float(np.sqrt(localization)),
        solvent_expulsion_amplitude=float(cross_length * density_amplitude),
        chain_length_stretched_exponential_amplitude=stretched_exponential,
        aggregate_density_amplitude=float(aggregate_amplitude),
        rod_length_pair_pressure_amplitude=length_pair_amplitude,
        rod_end_pair_pressure_amplitude=end_pair_amplitude,
    )


def evaluate_chapter6_wlc_solvent_rigid_scaling(
    asymptote: Chapter6WLCSolventRigidAsymptote,
    persistence_length: float,
) -> Chapter6WLCSolventRigidScaling:
    """Evaluate the leading solvent-renormalized powers at finite ``l_p``."""

    persistence = _positive(persistence_length, "persistence_length")
    stretched_exponent = (
        asymptote.chain_length_stretched_exponential_amplitude
        * persistence ** (1.0 / 5.0)
    )
    stretched_factor = float(np.exp(np.clip(stretched_exponent, -700.0, 700.0)))
    density = asymptote.nematic_density_amplitude * persistence ** (1.0 / 5.0)
    aggregate_density = (
        asymptote.aggregate_density_amplitude
        * persistence ** (-3.0 / 10.0)
        / stretched_factor
    )
    mean_length = (
        asymptote.mean_length_amplitude * np.sqrt(persistence) * stretched_factor
    )
    tail_gap = asymptote.tail_gap_amplitude / (np.sqrt(persistence) * stretched_factor)
    order_defect = asymptote.order_defect_amplitude * persistence ** (-4.0 / 5.0)
    localization = asymptote.localization_amplitude * persistence ** (4.0 / 5.0)
    curvature = asymptote.curvature_amplitude * persistence ** (3.0 / 5.0)
    modal_scale = asymptote.modal_scale_amplitude * persistence ** (2.0 / 5.0)
    solvent_log_density = float(
        asymptote.solvent_reservoir_chemical_potential
        - asymptote.rod_solvent_length_coefficient * density
        - asymptote.rod_solvent_constant * aggregate_density
    )
    solvent_density = float(np.exp(np.clip(solvent_log_density, -745.0, 700.0)))
    length_pair_pressure = (
        asymptote.rod_length_pair_pressure_amplitude
        * persistence ** (-1.0 / 10.0)
        / stretched_factor
    )
    end_pair_pressure = (
        asymptote.rod_end_pair_pressure_amplitude
        * persistence ** (-3.0 / 5.0)
        / stretched_factor**2
    )
    rod_solvent_pressure = solvent_density * (
        asymptote.rod_solvent_length_coefficient * density
        + asymptote.rod_solvent_constant * aggregate_density
    )
    return Chapter6WLCSolventRigidScaling(
        persistence_length=persistence,
        isotropic_molecular_density=asymptote.isotropic_molecular_density,
        isotropic_solvent_density=asymptote.isotropic_solvent_density,
        nematic_molecular_density=float(density),
        nematic_aggregate_density=float(aggregate_density),
        nematic_mean_length=float(mean_length),
        tail_gap=float(tail_gap),
        order_parameter=float(1.0 - order_defect),
        order_parameter_defect=float(order_defect),
        localization_parameter=float(localization),
        pole_curvature=float(curvature),
        modal_scale=float(modal_scale),
        nematic_solvent_log_density=solvent_log_density,
        nematic_solvent_density=solvent_density,
        rod_length_pair_pressure=float(length_pair_pressure),
        rod_end_pair_pressure=float(end_pair_pressure),
        rod_solvent_pressure=float(rod_solvent_pressure),
        maier_saupe_pressure_power=2.0 / 5.0,
    )


def _bisect_positive_root(function, lower: float, upper: float) -> float:
    left = float(lower)
    right = float(upper)
    left_value = float(function(left))
    right_value = float(function(right))
    if left_value * right_value > 0.0:
        raise ValueError("root interval does not bracket a sign change")
    for _ in range(160):
        midpoint = 0.5 * (left + right)
        value = float(function(midpoint))
        if left_value * value <= 0.0:
            right = midpoint
            right_value = value
        else:
            left = midpoint
            left_value = value
    return float(0.5 * (left + right))


def _meanfield_branch(
    asymptote: Chapter6WLCSolventRigidAsymptote,
    scaled_strength: float,
    pressure_coefficient: float,
    density_amplitude: float,
) -> Chapter6WLCSolventMeanFieldBranch:
    density = float(density_amplitude)
    pressure_slope = float(
        5.0 * pressure_coefficient * density ** (2.0 / 3.0) / 3.0
        - scaled_strength * asymptote.length_unit**2 * density
    )
    inverse_compressibility = float(pressure_slope / density)
    localization = float(
        (asymptote.angular_excluded_scale * density * np.sqrt(np.pi)) ** (2.0 / 3.0)
    )
    mean_length = float(
        np.sqrt(density * localization / (2.0 * asymptote.stacking_prefactor))
    )
    stretched_exponential = float(
        0.5 * np.pi * asymptote.rod_diameter**2 * asymptote.length_unit * density
    )
    monomer_amplitude = float(
        2.0 * localization - scaled_strength * asymptote.length_unit**2 * density
    )
    slope_scale = max(
        1.0,
        abs(5.0 * pressure_coefficient * density ** (2.0 / 3.0) / 3.0),
    )
    marginal = abs(pressure_slope) <= 2e-12 * slope_scale
    if marginal:
        stable = False
        status = "meanfield_saddle_node_marginal"
    elif pressure_slope > 0.0:
        stable = True
        status = "meanfield_lower_branch_stable"
    else:
        stable = False
        status = "meanfield_upper_branch_unstable"
    return Chapter6WLCSolventMeanFieldBranch(
        density_amplitude=density,
        pressure_slope=pressure_slope,
        scaled_inverse_compressibility=inverse_compressibility,
        localization_amplitude=localization,
        mean_length_amplitude=mean_length,
        tail_gap_amplitude=float(1.0 / mean_length),
        stretched_exponential_amplitude=stretched_exponential,
        order_defect_amplitude=float(3.0 / (2.0 * localization)),
        solvent_expulsion_amplitude=float(
            asymptote.rod_solvent_length_coefficient * density
        ),
        monomer_chemical_potential_amplitude=monomer_amplitude,
        mechanically_stable=stable,
        status=status,
    )


def evaluate_chapter6_wlc_solvent_meanfield_crossover(
    asymptote: Chapter6WLCSolventRigidAsymptote,
    scaled_maier_saupe_strength: float,
) -> Chapter6WLCSolventMeanFieldCrossover:
    """Solve the distinguished Onsager/Maier-Saupe amplitude equation."""

    strength = _nonnegative(
        scaled_maier_saupe_strength,
        "scaled_maier_saupe_strength",
    )
    pressure = asymptote.isotropic_osmotic_pressure
    length_unit = asymptote.length_unit
    coefficient = float(
        asymptote.angular_excluded_scale ** (2.0 / 3.0)
        * np.pi ** (1.0 / 3.0)
        / np.sqrt(2.0)
    )
    critical = float(
        5.0
        * coefficient
        / (3.0 * length_unit**2)
        * (coefficient / (6.0 * pressure)) ** (1.0 / 5.0)
    )
    if strength == 0.0:
        density = asymptote.nematic_density_amplitude
        return Chapter6WLCSolventMeanFieldCrossover(
            scaled_maier_saupe_strength=0.0,
            critical_scaled_maier_saupe_strength=critical,
            pressure_coefficient=coefficient,
            turning_density_amplitude=float("inf"),
            maximum_pressure=float("inf"),
            density_amplitudes=(density,),
            branches=(
                _meanfield_branch(
                    asymptote,
                    scaled_strength=0.0,
                    pressure_coefficient=coefficient,
                    density_amplitude=density,
                ),
            ),
            branch_exists=True,
            status="meanfield_crossover_onsager_limit",
        )

    turning = float((5.0 * coefficient / (3.0 * strength * length_unit**2)) ** 3)
    maximum = float(
        coefficient * turning ** (5.0 / 3.0)
        - 0.5 * strength * length_unit**2 * turning**2
    )
    relative_gap = (maximum - pressure) / max(1.0, pressure)
    if abs(strength / critical - 1.0) <= 2e-12:
        return Chapter6WLCSolventMeanFieldCrossover(
            scaled_maier_saupe_strength=strength,
            critical_scaled_maier_saupe_strength=critical,
            pressure_coefficient=coefficient,
            turning_density_amplitude=turning,
            maximum_pressure=maximum,
            density_amplitudes=(turning,),
            branches=(
                _meanfield_branch(
                    asymptote,
                    scaled_strength=strength,
                    pressure_coefficient=coefficient,
                    density_amplitude=turning,
                ),
            ),
            branch_exists=True,
            status="meanfield_crossover_saddle_node",
        )
    if relative_gap < 0.0:
        return Chapter6WLCSolventMeanFieldCrossover(
            scaled_maier_saupe_strength=strength,
            critical_scaled_maier_saupe_strength=critical,
            pressure_coefficient=coefficient,
            turning_density_amplitude=turning,
            maximum_pressure=maximum,
            density_amplitudes=(),
            branches=(),
            branch_exists=False,
            status="meanfield_crossover_no_pressure_root",
        )

    def residual(density: float) -> float:
        return float(
            coefficient * density ** (5.0 / 3.0)
            - 0.5 * strength * length_unit**2 * density**2
            - pressure
        )

    lower_root = _bisect_positive_root(residual, 0.0, turning)
    upper = 2.0 * turning
    while residual(upper) > 0.0:
        upper *= 2.0
    upper_root = _bisect_positive_root(residual, turning, upper)
    return Chapter6WLCSolventMeanFieldCrossover(
        scaled_maier_saupe_strength=strength,
        critical_scaled_maier_saupe_strength=critical,
        pressure_coefficient=coefficient,
        turning_density_amplitude=turning,
        maximum_pressure=maximum,
        density_amplitudes=(lower_root, upper_root),
        branches=(
            _meanfield_branch(
                asymptote,
                scaled_strength=strength,
                pressure_coefficient=coefficient,
                density_amplitude=lower_root,
            ),
            _meanfield_branch(
                asymptote,
                scaled_strength=strength,
                pressure_coefficient=coefficient,
                density_amplitude=upper_root,
            ),
        ),
        branch_exists=True,
        status="meanfield_crossover_two_pressure_roots",
    )


def evaluate_chapter6_wlc_solvent_meanfield_branch_scaling(
    asymptote: Chapter6WLCSolventRigidAsymptote,
    crossover: Chapter6WLCSolventMeanFieldCrossover,
    branch_index: int,
    persistence_length: float,
) -> Chapter6WLCSolventMeanFieldBranchScaling:
    """Evaluate tail and chemical-potential scaling on one amplitude root."""

    persistence = _positive(persistence_length, "persistence_length")
    if not isinstance(branch_index, (int, np.integer)):
        raise TypeError("branch_index must be an integer")
    if not 0 <= branch_index < len(crossover.branches):
        raise ValueError("branch_index does not identify an existing branch")
    branch = crossover.branches[branch_index]
    persistence_power = persistence ** (1.0 / 5.0)
    stretched_factor = float(
        np.exp(
            np.clip(
                branch.stretched_exponential_amplitude * persistence_power,
                -700.0,
                700.0,
            )
        )
    )
    density = branch.density_amplitude * persistence_power
    mean_length = branch.mean_length_amplitude * np.sqrt(persistence) * stretched_factor
    tail_gap = branch.tail_gap_amplitude / (np.sqrt(persistence) * stretched_factor)
    order_defect = branch.order_defect_amplitude * persistence ** (-4.0 / 5.0)
    physical_mu = (
        branch.monomer_chemical_potential_amplitude * persistence ** (-1.0 / 5.0)
        - tail_gap
    )
    solvent_log_density = float(
        asymptote.solvent_reservoir_chemical_potential
        - asymptote.rod_solvent_length_coefficient * density
    )
    return Chapter6WLCSolventMeanFieldBranchScaling(
        persistence_length=persistence,
        scaled_maier_saupe_strength=(crossover.scaled_maier_saupe_strength),
        branch_index=int(branch_index),
        nematic_molecular_density=float(density),
        nematic_mean_length=float(mean_length),
        tail_gap=float(tail_gap),
        order_parameter=float(1.0 - order_defect),
        order_parameter_defect=float(order_defect),
        physical_monomer_chemical_potential=float(physical_mu),
        nematic_solvent_log_density=solvent_log_density,
        nematic_solvent_density=float(
            np.exp(np.clip(solvent_log_density, -745.0, 700.0))
        ),
        mechanically_stable=branch.mechanically_stable,
        status=branch.status,
    )


def chapter6_wlc_solvent_fixed_meanfield_persistence_ceiling(
    asymptote: Chapter6WLCSolventRigidAsymptote,
    maier_saupe_strength: float,
) -> float:
    """Return ``l_p,c`` where fixed ``U`` reaches the scaled saddle node."""

    strength = _positive(maier_saupe_strength, "maier_saupe_strength")
    crossover = evaluate_chapter6_wlc_solvent_meanfield_crossover(
        asymptote,
        scaled_maier_saupe_strength=0.0,
    )
    return float(
        (crossover.critical_scaled_maier_saupe_strength / strength) ** (5.0 / 2.0)
    )

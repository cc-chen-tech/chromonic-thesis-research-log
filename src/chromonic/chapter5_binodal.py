"""Derivative-consistent Chapter 5 length-orientation thermodynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import (
    AngularGrid,
    boltzmann_odf,
    integrate,
    length_dependent_onsager_field,
    legendre_p2,
    nematic_order_parameter,
    normalize_odf,
    orientational_entropy,
    solve_length_dependent_onsager_odf,
)


@dataclass(frozen=True)
class Chapter5PhaseFunctionalState:
    """One length- and orientation-resolved Chapter 5 phase state."""

    beta: float
    stacking_energy: float
    excluded_volume_scale: float
    lengths: np.ndarray
    aggregate_densities: np.ndarray
    distributions: np.ndarray
    aggregate_density: float
    molecular_density: float
    molecular_weights: np.ndarray
    orientational_entropies: np.ndarray
    shared_onsager_field: np.ndarray
    row_pair_averages: np.ndarray
    angular_pair_average: float
    stacking_free_energy_density: float
    mixing_free_energy_density: float
    orientational_free_energy_density: float
    excluded_volume_free_energy_density: float
    free_energy_density: float
    aggregate_chemical_potentials: np.ndarray
    osmotic_pressure: float
    stationary_candidate_distributions: np.ndarray
    odf_residuals: np.ndarray
    max_odf_residual: float
    order_parameters: np.ndarray
    odf_stationarity_status: str


@dataclass(frozen=True)
class Chapter5PhaseODFResult:
    """Natural-iteration solution of one Chapter 5 phase ODF problem."""

    state: Chapter5PhaseFunctionalState
    residual_history: tuple[float, ...]
    order_parameter_history: tuple[tuple[float, ...], ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5CloudShadowResidual:
    """Length-resolved I-cloud/N-shadow common-tangent residual."""

    parent_length_probabilities: np.ndarray
    cloud_aggregate_density: float
    shadow_aggregate_densities: np.ndarray
    cloud: Chapter5PhaseFunctionalState
    shadow: Chapter5PhaseODFResult
    chemical_potential_residuals: np.ndarray
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    odf_converged: bool
    aggregate_density_relative_contrast: float
    composition_l1_contrast: float
    maximum_shadow_order_parameter: float
    nontrivial: bool
    status: str


@dataclass(frozen=True)
class Chapter5CloudShadowRoot:
    """Damped-Newton solution of the Chapter 5 cloud-shadow equations."""

    result: Chapter5CloudShadowResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5CloudShadowContinuationPoint:
    """One parent-composition point on a Chapter 5 cloud-shadow path."""

    parent_length_probabilities: np.ndarray
    root: Chapter5CloudShadowRoot
    cloud_length_probabilities: np.ndarray
    shadow_length_probabilities: np.ndarray
    enrichment_ratios: np.ndarray
    cloud_mean_length: float
    shadow_mean_length: float
    mean_length_fractionation_ratio: float


@dataclass(frozen=True)
class Chapter5CloudShadowParentContinuation:
    """Cloud-shadow roots continued over parent length composition."""

    points: tuple[Chapter5CloudShadowContinuationPoint, ...]
    max_abs_residual: float
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5InteriorBinodalResidual:
    """Finite-phase-fraction Chapter 5 common-tangent residual."""

    lengths: np.ndarray
    parent_aggregate_densities: np.ndarray
    isotropic_aggregate_densities: np.ndarray
    nematic_aggregate_densities: np.ndarray
    nematic_fraction: float
    isotropic: Chapter5PhaseFunctionalState
    nematic: Chapter5PhaseODFResult
    mixture_aggregate_densities: np.ndarray
    lever_rule_residuals: np.ndarray
    chemical_potential_residuals: np.ndarray
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    max_abs_lever_rule_residual: float
    odf_converged: bool
    isotropic_mean_length: float
    nematic_mean_length: float
    mean_length_fractionation_ratio: float
    nontrivial: bool
    status: str


@dataclass(frozen=True)
class Chapter5InteriorBinodalRoot:
    """Damped-Newton solution of a finite-fraction Chapter 5 binodal."""

    result: Chapter5InteriorBinodalResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5InteriorBinodalContinuationPoint:
    """One finite-fraction point on a Chapter 5 parent path."""

    parent_aggregate_densities: np.ndarray
    root: Chapter5InteriorBinodalRoot
    isotropic_length_probabilities: np.ndarray
    nematic_length_probabilities: np.ndarray
    enrichment_ratios: np.ndarray
    mean_length_fractionation_ratio: float


@dataclass(frozen=True)
class Chapter5InteriorBinodalContinuation:
    """Finite-phase-fraction Chapter 5 binodal continuation."""

    points: tuple[Chapter5InteriorBinodalContinuationPoint, ...]
    max_abs_residual: float
    max_abs_lever_rule_residual: float
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5InteriorGridRefinementPoint:
    """One angular discretization of an interior Chapter 5 binodal."""

    grid_points: int
    azimuth_points: int
    root: Chapter5InteriorBinodalRoot
    nematic_fraction: float
    isotropic_length_probabilities: np.ndarray
    nematic_length_probabilities: np.ndarray
    mean_length_fractionation_ratio: float


@dataclass(frozen=True)
class Chapter5InteriorGridRefinement:
    """Angular-grid stability of a finite-fraction Chapter 5 binodal."""

    points: tuple[Chapter5InteriorGridRefinementPoint, ...]
    nematic_fractions: np.ndarray
    mean_length_fractionation_ratios: np.ndarray
    max_nematic_fraction_spread: float
    max_mean_length_fractionation_spread: float
    max_isotropic_composition_spread: float
    max_nematic_composition_spread: float
    max_abs_lever_rule_residual: float
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter5CloudShadowLengthCutoffPoint:
    """One length cutoff of a geometric-parent cloud-shadow root."""

    length_cutoff: int
    root: Chapter5CloudShadowRoot
    parent_length_probabilities: np.ndarray
    cloud_density: float
    shadow_density: float
    parent_mean_length: float
    shadow_mean_length: float
    mean_length_fractionation_ratio: float
    longest_shadow_fraction: float


@dataclass(frozen=True)
class Chapter5CloudShadowLengthCutoffRefinement:
    """Length-cutoff stability of geometric-parent cloud-shadow roots."""

    geometric_ratio: float
    points: tuple[Chapter5CloudShadowLengthCutoffPoint, ...]
    cloud_densities: np.ndarray
    shadow_densities: np.ndarray
    mean_length_fractionation_ratios: np.ndarray
    longest_shadow_fractions: np.ndarray
    max_mean_length_fractionation_spread: float
    tail_enrichment_slopes: np.ndarray
    tail_log_ratio_margins: np.ndarray
    tail_effective_length_ratios: np.ndarray
    tail_normalizability_status: str
    converged: bool
    status: str


def _validate_phase_inputs(
    grid: AngularGrid,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    distributions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    densities = np.asarray(aggregate_densities, dtype=float)
    distributions = np.asarray(distributions, dtype=float)
    if lengths.ndim != 1 or lengths.size == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if densities.shape != lengths.shape:
        raise ValueError("aggregate_densities must match lengths")
    if distributions.shape != (lengths.size, grid.nodes.size):
        raise ValueError(
            "distributions must have shape (num_lengths, num_grid_points)"
        )
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")
    if np.any(~np.isfinite(distributions)) or np.any(distributions < 0.0):
        raise ValueError("distributions must be finite and nonnegative")
    normalized = np.vstack(
        [normalize_odf(grid, distribution) for distribution in distributions]
    )
    return lengths, densities, normalized


def evaluate_chapter5_phase_functional(
    grid: AngularGrid,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    distributions: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int = 192,
    stationarity_tolerance: float = 1e-8,
) -> Chapter5PhaseFunctionalState:
    """Evaluate the Chapter 5 phase functional and all density derivatives."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    excluded_volume_scale = float(excluded_volume_scale)
    stationarity_tolerance = float(stationarity_tolerance)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0.0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if not np.isfinite(stationarity_tolerance) or stationarity_tolerance <= 0.0:
        raise ValueError("stationarity_tolerance must be finite and positive")

    lengths, densities, normalized = _validate_phase_inputs(
        grid,
        lengths,
        aggregate_densities,
        distributions,
    )
    aggregate_density = float(np.sum(densities))
    molecular_density = float(np.dot(lengths, densities))
    molecular_weights = lengths * densities / molecular_density
    orientational_entropies = np.asarray(
        [orientational_entropy(grid, row) for row in normalized],
        dtype=float,
    )
    field = length_dependent_onsager_field(
        grid=grid,
        distributions=normalized,
        molecular_weights=molecular_weights,
        azimuth_points=azimuth_points,
    )
    row_pair_averages = np.asarray(
        [integrate(grid, row * field) for row in normalized],
        dtype=float,
    )
    angular_pair_average = float(
        np.dot(molecular_weights, row_pair_averages)
    )

    stacking = beta * stacking_energy * aggregate_density
    mixing = float(np.sum(densities * (np.log(densities) - 1.0)))
    orientational = float(np.dot(densities, orientational_entropies))
    excluded = float(
        excluded_volume_scale
        * molecular_density
        * molecular_density
        * angular_pair_average
    )
    free_energy = float(stacking + mixing + orientational + excluded)
    chemical_potentials = (
        np.log(densities)
        + beta * stacking_energy
        + orientational_entropies
        + 2.0
        * excluded_volume_scale
        * lengths
        * molecular_density
        * row_pair_averages
    )
    pressure = float(np.dot(densities, chemical_potentials) - free_energy)

    stationary_candidates = np.vstack(
        [
            boltzmann_odf(
                grid,
                2.0
                * excluded_volume_scale
                * molecular_density
                * length
                * field,
            )
            for length in lengths
        ]
    )
    odf_residuals = normalized - stationary_candidates
    max_odf_residual = float(np.max(np.abs(odf_residuals)))
    order_parameters = np.asarray(
        [nematic_order_parameter(grid, row) for row in normalized],
        dtype=float,
    )

    return Chapter5PhaseFunctionalState(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        lengths=lengths.copy(),
        aggregate_densities=densities.copy(),
        distributions=normalized.copy(),
        aggregate_density=aggregate_density,
        molecular_density=molecular_density,
        molecular_weights=molecular_weights.copy(),
        orientational_entropies=orientational_entropies,
        shared_onsager_field=field.copy(),
        row_pair_averages=row_pair_averages,
        angular_pair_average=angular_pair_average,
        stacking_free_energy_density=float(stacking),
        mixing_free_energy_density=mixing,
        orientational_free_energy_density=orientational,
        excluded_volume_free_energy_density=excluded,
        free_energy_density=free_energy,
        aggregate_chemical_potentials=chemical_potentials,
        osmotic_pressure=pressure,
        stationary_candidate_distributions=stationary_candidates,
        odf_residuals=odf_residuals,
        max_odf_residual=max_odf_residual,
        order_parameters=order_parameters,
        odf_stationarity_status=(
            "stationary"
            if max_odf_residual <= stationarity_tolerance
            else "trial_odf_not_stationary"
        ),
    )


def solve_chapter5_phase_odf(
    grid: AngularGrid,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    initial_distributions: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    damping: float = 0.25,
    tolerance: float = 1e-8,
    max_iterations: int = 500,
    azimuth_points: int = 192,
) -> Chapter5PhaseODFResult:
    """Minimize the Chapter 5 phase functional over length-dependent ODFs."""

    initial_state = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        distributions=initial_distributions,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    iteration = solve_length_dependent_onsager_odf(
        grid=grid,
        lengths=initial_state.lengths,
        initial_distributions=initial_state.distributions,
        molecular_weights=initial_state.molecular_weights,
        concentration=initial_state.molecular_density,
        excluded_volume_scale=initial_state.excluded_volume_scale,
        damping=damping,
        tolerance=tolerance,
        max_iterations=max_iterations,
        azimuth_points=azimuth_points,
    )
    undamped_tolerance = float(tolerance) / float(damping) * 1.1
    final_state = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=initial_state.lengths,
        aggregate_densities=initial_state.aggregate_densities,
        distributions=iteration.distributions,
        beta=initial_state.beta,
        stacking_energy=initial_state.stacking_energy,
        excluded_volume_scale=initial_state.excluded_volume_scale,
        azimuth_points=azimuth_points,
        stationarity_tolerance=undamped_tolerance,
    )
    converged = bool(
        iteration.converged
        and final_state.max_odf_residual <= undamped_tolerance
    )
    return Chapter5PhaseODFResult(
        state=final_state,
        residual_history=iteration.residual_history,
        order_parameter_history=iteration.order_parameter_history,
        iterations=iteration.iterations,
        converged=converged,
        status=(
            "stationary_odf"
            if converged
            else "odf_iteration_not_converged"
        ),
    )


def _assemble_cloud_shadow_residual(
    parent: np.ndarray,
    cloud_density: float,
    shadow_densities: np.ndarray,
    cloud: Chapter5PhaseFunctionalState,
    shadow: Chapter5PhaseODFResult,
    nontrivial_tolerance: float,
) -> Chapter5CloudShadowResidual:
    chemical_residuals = (
        cloud.aggregate_chemical_potentials
        - shadow.state.aggregate_chemical_potentials
    )
    pressure_residual = float(
        cloud.osmotic_pressure - shadow.state.osmotic_pressure
    )
    residual_vector = np.concatenate(
        [chemical_residuals, np.array([pressure_residual], dtype=float)]
    )
    shadow_density = shadow.state.aggregate_density
    density_contrast = float(
        abs(shadow_density - cloud_density)
        / max(cloud_density, shadow_density, 1e-15)
    )
    shadow_composition = shadow_densities / float(np.sum(shadow_densities))
    composition_contrast = float(np.sum(np.abs(shadow_composition - parent)))
    maximum_order = float(np.max(np.abs(shadow.state.order_parameters)))
    nontrivial = bool(
        density_contrast > nontrivial_tolerance
        or composition_contrast > nontrivial_tolerance
        or maximum_order > nontrivial_tolerance
    )
    odf_converged = bool(shadow.converged)
    return Chapter5CloudShadowResidual(
        parent_length_probabilities=parent.copy(),
        cloud_aggregate_density=cloud_density,
        shadow_aggregate_densities=shadow_densities.copy(),
        cloud=cloud,
        shadow=shadow,
        chemical_potential_residuals=chemical_residuals,
        pressure_residual=pressure_residual,
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
        odf_converged=odf_converged,
        aggregate_density_relative_contrast=density_contrast,
        composition_l1_contrast=composition_contrast,
        maximum_shadow_order_parameter=maximum_order,
        nontrivial=nontrivial,
        status=(
            "cloud_shadow_residual_ready"
            if odf_converged
            else "shadow_odf_not_converged"
        ),
    )


def evaluate_chapter5_cloud_shadow_residual(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_length_probabilities: np.ndarray,
    log_cloud_aggregate_density: float,
    log_shadow_aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    azimuth_points: int = 192,
    nontrivial_tolerance: float = 1e-4,
) -> Chapter5CloudShadowResidual:
    """Evaluate balanced chemical-potential and pressure cloud equations."""

    lengths = np.asarray(lengths, dtype=float)
    parent = np.asarray(parent_length_probabilities, dtype=float)
    log_shadow = np.asarray(log_shadow_aggregate_densities, dtype=float)
    log_cloud = float(log_cloud_aggregate_density)
    seed_strength = float(shadow_seed_strength)
    nontrivial_tolerance = float(nontrivial_tolerance)
    if lengths.ndim != 1 or lengths.size == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if parent.shape != lengths.shape:
        raise ValueError("parent_length_probabilities must match lengths")
    if log_shadow.shape != lengths.shape:
        raise ValueError("log_shadow_aggregate_densities must match lengths")
    if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_length_probabilities must be finite and positive")
    if not np.isfinite(log_cloud) or np.any(~np.isfinite(log_shadow)):
        raise ValueError("log density variables must be finite")
    if not np.isfinite(seed_strength) or seed_strength < 0.0:
        raise ValueError("shadow_seed_strength must be finite and nonnegative")
    if not np.isfinite(nontrivial_tolerance) or nontrivial_tolerance <= 0.0:
        raise ValueError("nontrivial_tolerance must be finite and positive")

    parent = parent / float(np.sum(parent))
    cloud_density = float(np.exp(log_cloud))
    shadow_densities = np.exp(log_shadow)
    if not np.isfinite(cloud_density) or not np.all(np.isfinite(shadow_densities)):
        raise ValueError("log density variables overflowed")
    cloud_densities = cloud_density * parent
    uniform = np.ones((lengths.size, grid.nodes.size), dtype=float)
    cloud = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=cloud_densities,
        distributions=uniform,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    shadow_seed = np.vstack(
        [
            np.exp(seed_strength * length * legendre_p2(grid.nodes))
            for length in lengths
        ]
    )
    shadow = solve_chapter5_phase_odf(
        grid=grid,
        lengths=lengths,
        aggregate_densities=shadow_densities,
        initial_distributions=shadow_seed,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        damping=odf_damping,
        tolerance=odf_tolerance,
        max_iterations=odf_max_iterations,
        azimuth_points=azimuth_points,
    )
    return _assemble_cloud_shadow_residual(
        parent=parent,
        cloud_density=cloud_density,
        shadow_densities=shadow_densities,
        cloud=cloud,
        shadow=shadow,
        nontrivial_tolerance=nontrivial_tolerance,
    )


def solve_chapter5_cloud_shadow_root(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_length_probabilities: np.ndarray,
    initial_log_cloud_aggregate_density: float,
    initial_log_shadow_aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    root_tolerance: float = 1e-7,
    max_iterations: int = 16,
    finite_difference_step: float = 1e-4,
    azimuth_points: int = 192,
    nontrivial_tolerance: float = 1e-4,
    minimum_shadow_order_parameter: float = 0.05,
) -> Chapter5CloudShadowRoot:
    """Solve cloud-shadow coexistence after eliminating cloud pressure."""

    lengths = np.asarray(lengths, dtype=float)
    initial_shadow = np.asarray(
        initial_log_shadow_aggregate_densities,
        dtype=float,
    )
    root_tolerance = float(root_tolerance)
    finite_difference_step = float(finite_difference_step)
    minimum_shadow_order_parameter = float(minimum_shadow_order_parameter)
    max_iterations = int(max_iterations)
    if initial_shadow.shape != lengths.shape:
        raise ValueError(
            "initial_log_shadow_aggregate_densities must match lengths"
        )
    if not np.isfinite(root_tolerance) or root_tolerance <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    if max_iterations < 0:
        raise ValueError("max_iterations must be nonnegative")
    if (
        not np.isfinite(minimum_shadow_order_parameter)
        or minimum_shadow_order_parameter < 0.0
    ):
        raise ValueError(
            "minimum_shadow_order_parameter must be finite and nonnegative"
        )
    if not np.isfinite(float(initial_log_cloud_aggregate_density)):
        raise ValueError("initial_log_cloud_aggregate_density must be finite")

    parent = np.asarray(parent_length_probabilities, dtype=float)
    if parent.shape != lengths.shape:
        raise ValueError("parent_length_probabilities must match lengths")
    if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_length_probabilities must be finite and positive")
    parent = parent / float(np.sum(parent))
    uniform = np.ones((lengths.size, grid.nodes.size), dtype=float)
    unit_cloud = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=parent,
        distributions=uniform,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    cloud_pressure_quadratic_coefficient = (
        unit_cloud.excluded_volume_free_energy_density
    )
    seed_strength = float(shadow_seed_strength)
    shadow_seed = np.vstack(
        [
            np.exp(seed_strength * length * legendre_p2(grid.nodes))
            for length in lengths
        ]
    )

    def evaluate(log_shadow: np.ndarray) -> Chapter5CloudShadowResidual:
        shadow_densities = np.exp(log_shadow)
        if np.any(~np.isfinite(shadow_densities)):
            raise ValueError("log shadow density variables overflowed")
        shadow = solve_chapter5_phase_odf(
            grid=grid,
            lengths=lengths,
            aggregate_densities=shadow_densities,
            initial_distributions=shadow_seed,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            damping=odf_damping,
            tolerance=odf_tolerance,
            max_iterations=odf_max_iterations,
            azimuth_points=azimuth_points,
        )
        shadow_pressure = shadow.state.osmotic_pressure
        coefficient = cloud_pressure_quadratic_coefficient
        if coefficient > 0.0:
            discriminant = 1.0 + 4.0 * coefficient * shadow_pressure
            if discriminant <= 0.0:
                raise ValueError("shadow pressure has no positive cloud match")
            cloud_density = (
                -1.0 + float(np.sqrt(discriminant))
            ) / (2.0 * coefficient)
        else:
            cloud_density = float(shadow_pressure)
        if not np.isfinite(cloud_density) or cloud_density <= 0.0:
            raise ValueError("pressure-matched cloud density must be positive")
        cloud = evaluate_chapter5_phase_functional(
            grid=grid,
            lengths=lengths,
            aggregate_densities=cloud_density * parent,
            distributions=uniform,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            azimuth_points=azimuth_points,
        )
        return _assemble_cloud_shadow_residual(
            parent=parent,
            cloud_density=cloud_density,
            shadow_densities=shadow_densities,
            cloud=cloud,
            shadow=shadow,
            nontrivial_tolerance=nontrivial_tolerance,
        )

    x = initial_shadow.copy()
    if np.any(~np.isfinite(x)):
        raise ValueError("initial log density variables must be finite")
    current = evaluate(x)
    residual_history = [current.max_abs_residual]
    step_history = []

    if x.size == 1:
        lower_x = x.copy()
        lower = current
        for scan_index in range(1, 21):
            upper_x = x + 0.05 * scan_index
            upper = evaluate(upper_x)
            residual_history.append(upper.max_abs_residual)
            if (
                upper.odf_converged
                and upper.maximum_shadow_order_parameter
                >= minimum_shadow_order_parameter
                and lower.chemical_potential_residuals[0]
                * upper.chemical_potential_residuals[0]
                <= 0.0
            ):
                for _ in range(48):
                    midpoint_x = 0.5 * (lower_x + upper_x)
                    midpoint = evaluate(midpoint_x)
                    residual_history.append(midpoint.max_abs_residual)
                    if midpoint.max_abs_residual <= root_tolerance:
                        return Chapter5CloudShadowRoot(
                            result=midpoint,
                            residual_norm_history=tuple(residual_history),
                            step_norm_history=tuple(step_history),
                            iterations=len(residual_history) - 1,
                            converged=True,
                            status="nontrivial_cloud_shadow_root",
                        )
                    if (
                        lower.chemical_potential_residuals[0]
                        * midpoint.chemical_potential_residuals[0]
                        <= 0.0
                    ):
                        upper_x = midpoint_x
                        upper = midpoint
                    else:
                        lower_x = midpoint_x
                        lower = midpoint
                current = midpoint
                x = midpoint_x
                break
            if (
                upper.odf_converged
                and upper.maximum_shadow_order_parameter
                >= minimum_shadow_order_parameter
            ):
                lower_x = upper_x
                lower = upper
                if upper.max_abs_residual < current.max_abs_residual:
                    x = upper_x
                    current = upper

    for iteration in range(max_iterations):
        if (
            current.max_abs_residual <= root_tolerance
            and current.odf_converged
            and current.nontrivial
            and current.maximum_shadow_order_parameter
            >= minimum_shadow_order_parameter
        ):
            return Chapter5CloudShadowRoot(
                result=current,
                residual_norm_history=tuple(residual_history),
                step_norm_history=tuple(step_history),
                iterations=iteration,
                converged=True,
                status="nontrivial_cloud_shadow_root",
            )

        base_residual = current.chemical_potential_residuals
        jacobian = np.empty((base_residual.size, x.size), dtype=float)
        for column in range(x.size):
            dx = finite_difference_step * max(1.0, abs(float(x[column])))
            shifted = x.copy()
            shifted[column] += dx
            shifted_result = evaluate(shifted)
            jacobian[:, column] = (
                shifted_result.chemical_potential_residuals - base_residual
            ) / dx

        try:
            step = np.linalg.solve(jacobian, -base_residual)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(jacobian, -base_residual, rcond=None)
        if np.any(~np.isfinite(step)):
            break

        accepted = False
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate_x = x + damping * step
            try:
                candidate = evaluate(candidate_x)
            except (FloatingPointError, OverflowError, ValueError):
                continue
            if (
                candidate.odf_converged
                and candidate.maximum_shadow_order_parameter
                >= minimum_shadow_order_parameter
                and candidate.max_abs_residual < current.max_abs_residual
            ):
                x = candidate_x
                current = candidate
                residual_history.append(current.max_abs_residual)
                step_history.append(
                    float(np.linalg.norm(damping * step, ord=np.inf))
                )
                accepted = True
                break
        if not accepted:
            break

    converged = bool(
        current.max_abs_residual <= root_tolerance
        and current.odf_converged
        and current.nontrivial
        and current.maximum_shadow_order_parameter
        >= minimum_shadow_order_parameter
    )
    if converged:
        status = "nontrivial_cloud_shadow_root"
    elif current.max_abs_residual <= root_tolerance and not current.nontrivial:
        status = "identical_phase_root_rejected"
    elif not current.odf_converged:
        status = "shadow_odf_not_converged"
    else:
        status = "cloud_shadow_root_not_converged"
    return Chapter5CloudShadowRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        status=status,
    )


def continue_chapter5_cloud_shadow_parent_path(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_path: tuple[np.ndarray, ...],
    initial_log_cloud_aggregate_density: float,
    initial_log_shadow_aggregate_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    root_tolerance: float = 1e-7,
    root_max_iterations: int = 16,
    finite_difference_step: float = 1e-4,
    azimuth_points: int = 192,
    nontrivial_tolerance: float = 1e-4,
    minimum_shadow_order_parameter: float = 0.05,
) -> Chapter5CloudShadowParentContinuation:
    """Continue a nontrivial cloud-shadow root over parent compositions."""

    if len(parent_path) == 0:
        raise ValueError("parent_path must contain at least one composition")
    lengths = np.asarray(lengths, dtype=float)
    log_cloud = float(initial_log_cloud_aggregate_density)
    log_shadow = np.asarray(
        initial_log_shadow_aggregate_densities,
        dtype=float,
    ).copy()
    points = []

    for parent_values in parent_path:
        parent = np.asarray(parent_values, dtype=float)
        if parent.shape != lengths.shape:
            raise ValueError("each parent composition must match lengths")
        if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
            raise ValueError("parent compositions must be finite and positive")
        parent = parent / float(np.sum(parent))
        root = solve_chapter5_cloud_shadow_root(
            grid=grid,
            lengths=lengths,
            parent_length_probabilities=parent,
            initial_log_cloud_aggregate_density=log_cloud,
            initial_log_shadow_aggregate_densities=log_shadow,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            shadow_seed_strength=shadow_seed_strength,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            max_iterations=root_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
            nontrivial_tolerance=nontrivial_tolerance,
            minimum_shadow_order_parameter=minimum_shadow_order_parameter,
        )
        result = root.result
        cloud_probabilities = (
            result.cloud.aggregate_densities
            / result.cloud.aggregate_density
        )
        shadow_probabilities = (
            result.shadow_aggregate_densities
            / result.shadow.state.aggregate_density
        )
        cloud_mean_length = float(np.dot(lengths, cloud_probabilities))
        shadow_mean_length = float(np.dot(lengths, shadow_probabilities))
        points.append(
            Chapter5CloudShadowContinuationPoint(
                parent_length_probabilities=parent.copy(),
                root=root,
                cloud_length_probabilities=cloud_probabilities.copy(),
                shadow_length_probabilities=shadow_probabilities.copy(),
                enrichment_ratios=(
                    shadow_probabilities / cloud_probabilities
                ),
                cloud_mean_length=cloud_mean_length,
                shadow_mean_length=shadow_mean_length,
                mean_length_fractionation_ratio=(
                    shadow_mean_length / cloud_mean_length
                ),
            )
        )
        if not root.converged:
            break
        log_cloud = float(np.log(result.cloud_aggregate_density))
        log_shadow = np.log(result.shadow_aggregate_densities)

    point_tuple = tuple(points)
    converged = bool(
        len(point_tuple) == len(parent_path)
        and all(point.root.converged for point in point_tuple)
    )
    return Chapter5CloudShadowParentContinuation(
        points=point_tuple,
        max_abs_residual=float(
            max(point.root.result.max_abs_residual for point in point_tuple)
        ),
        converged=converged,
        status=(
            "parent_cloud_shadow_path_converged"
            if converged
            else "parent_cloud_shadow_path_incomplete"
        ),
    )


def _stable_sigmoid(value: float) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("logit value must be finite")
    if value >= 0.0:
        return float(1.0 / (1.0 + np.exp(-value)))
    exp_value = float(np.exp(value))
    return float(exp_value / (1.0 + exp_value))


def evaluate_chapter5_interior_binodal_residual(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_aggregate_densities: np.ndarray,
    log_nematic_aggregate_densities: np.ndarray,
    nematic_fraction_logit: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    azimuth_points: int = 192,
    nontrivial_tolerance: float = 1e-4,
) -> Chapter5InteriorBinodalResidual:
    """Evaluate an interior binodal after exact lever-rule elimination."""

    lengths = np.asarray(lengths, dtype=float)
    parent = np.asarray(parent_aggregate_densities, dtype=float)
    log_nematic = np.asarray(log_nematic_aggregate_densities, dtype=float)
    if lengths.ndim != 1 or lengths.size == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if parent.shape != lengths.shape:
        raise ValueError("parent_aggregate_densities must match lengths")
    if log_nematic.shape != lengths.shape:
        raise ValueError("log_nematic_aggregate_densities must match lengths")
    if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_aggregate_densities must be finite and positive")
    if np.any(~np.isfinite(log_nematic)):
        raise ValueError("log_nematic_aggregate_densities must be finite")
    if not np.isfinite(nontrivial_tolerance) or nontrivial_tolerance <= 0.0:
        raise ValueError("nontrivial_tolerance must be finite and positive")

    fraction = _stable_sigmoid(nematic_fraction_logit)
    nematic_densities = np.exp(log_nematic)
    if np.any(~np.isfinite(nematic_densities)):
        raise ValueError("log_nematic_aggregate_densities overflowed")
    isotropic_densities = (
        parent - fraction * nematic_densities
    ) / (1.0 - fraction)
    if np.any(~np.isfinite(isotropic_densities)) or np.any(isotropic_densities <= 0.0):
        raise ValueError("lever rule implies nonpositive isotropic densities")

    uniform = np.ones((lengths.size, grid.nodes.size), dtype=float)
    isotropic = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=isotropic_densities,
        distributions=uniform,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    seed_strength = float(shadow_seed_strength)
    nematic_seed = np.vstack(
        [
            np.exp(seed_strength * length * legendre_p2(grid.nodes))
            for length in lengths
        ]
    )
    nematic = solve_chapter5_phase_odf(
        grid=grid,
        lengths=lengths,
        aggregate_densities=nematic_densities,
        initial_distributions=nematic_seed,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        damping=odf_damping,
        tolerance=odf_tolerance,
        max_iterations=odf_max_iterations,
        azimuth_points=azimuth_points,
    )
    mixture = (
        (1.0 - fraction) * isotropic_densities
        + fraction * nematic_densities
    )
    lever_residuals = parent - mixture
    chemical_residuals = (
        isotropic.aggregate_chemical_potentials
        - nematic.state.aggregate_chemical_potentials
    )
    pressure_residual = float(
        isotropic.osmotic_pressure - nematic.state.osmotic_pressure
    )
    residual_vector = np.concatenate(
        [chemical_residuals, np.array([pressure_residual], dtype=float)]
    )
    isotropic_mean_length = float(
        isotropic.molecular_density / isotropic.aggregate_density
    )
    nematic_mean_length = float(
        nematic.state.molecular_density / nematic.state.aggregate_density
    )
    maximum_order = float(np.max(np.abs(nematic.state.order_parameters)))
    nontrivial = bool(
        0.0 < fraction < 1.0
        and maximum_order > nontrivial_tolerance
        and np.max(np.abs(nematic_densities - isotropic_densities))
        > nontrivial_tolerance
    )
    return Chapter5InteriorBinodalResidual(
        lengths=lengths.copy(),
        parent_aggregate_densities=parent.copy(),
        isotropic_aggregate_densities=isotropic_densities.copy(),
        nematic_aggregate_densities=nematic_densities.copy(),
        nematic_fraction=fraction,
        isotropic=isotropic,
        nematic=nematic,
        mixture_aggregate_densities=mixture,
        lever_rule_residuals=lever_residuals,
        chemical_potential_residuals=chemical_residuals,
        pressure_residual=pressure_residual,
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
        max_abs_lever_rule_residual=float(
            np.max(np.abs(lever_residuals))
        ),
        odf_converged=bool(nematic.converged),
        isotropic_mean_length=isotropic_mean_length,
        nematic_mean_length=nematic_mean_length,
        mean_length_fractionation_ratio=(
            nematic_mean_length / isotropic_mean_length
        ),
        nontrivial=nontrivial,
        status=(
            "interior_residual_ready"
            if nematic.converged
            else "nematic_odf_not_converged"
        ),
    )


def solve_chapter5_interior_binodal_root(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_aggregate_densities: np.ndarray,
    initial_log_nematic_aggregate_densities: np.ndarray,
    initial_nematic_fraction_logit: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    root_tolerance: float = 1e-7,
    max_iterations: int = 16,
    finite_difference_step: float = 1e-4,
    azimuth_points: int = 192,
    nontrivial_tolerance: float = 1e-4,
    minimum_nematic_order_parameter: float = 0.05,
) -> Chapter5InteriorBinodalRoot:
    """Solve the lever-eliminated finite-fraction binodal equations."""

    lengths = np.asarray(lengths, dtype=float)
    initial_log_nematic = np.asarray(
        initial_log_nematic_aggregate_densities,
        dtype=float,
    )
    if initial_log_nematic.shape != lengths.shape:
        raise ValueError(
            "initial_log_nematic_aggregate_densities must match lengths"
        )
    root_tolerance = float(root_tolerance)
    finite_difference_step = float(finite_difference_step)
    minimum_nematic_order_parameter = float(minimum_nematic_order_parameter)
    max_iterations = int(max_iterations)
    if not np.isfinite(root_tolerance) or root_tolerance <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    if (
        not np.isfinite(minimum_nematic_order_parameter)
        or minimum_nematic_order_parameter < 0.0
    ):
        raise ValueError(
            "minimum_nematic_order_parameter must be finite and nonnegative"
        )
    if max_iterations < 0:
        raise ValueError("max_iterations must be nonnegative")

    def evaluate(vector: np.ndarray) -> Chapter5InteriorBinodalResidual:
        return evaluate_chapter5_interior_binodal_residual(
            grid=grid,
            lengths=lengths,
            parent_aggregate_densities=parent_aggregate_densities,
            log_nematic_aggregate_densities=vector[:-1],
            nematic_fraction_logit=float(vector[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            shadow_seed_strength=shadow_seed_strength,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            azimuth_points=azimuth_points,
            nontrivial_tolerance=nontrivial_tolerance,
        )

    x = np.concatenate(
        [
            initial_log_nematic,
            np.array([float(initial_nematic_fraction_logit)], dtype=float),
        ]
    )
    if np.any(~np.isfinite(x)):
        raise ValueError("initial interior variables must be finite")
    current = evaluate(x)
    residual_history = [current.max_abs_residual]
    step_history = []

    def admissible(result: Chapter5InteriorBinodalResidual) -> bool:
        return bool(
            result.odf_converged
            and result.nontrivial
            and np.max(np.abs(result.nematic.state.order_parameters))
            >= minimum_nematic_order_parameter
        )

    for iteration in range(max_iterations):
        if current.max_abs_residual <= root_tolerance and admissible(current):
            return Chapter5InteriorBinodalRoot(
                result=current,
                residual_norm_history=tuple(residual_history),
                step_norm_history=tuple(step_history),
                iterations=iteration,
                converged=True,
                status="nontrivial_interior_binodal_root",
            )

        base = current.residual_vector
        jacobian = np.empty((base.size, x.size), dtype=float)
        for column in range(x.size):
            dx = finite_difference_step * max(1.0, abs(float(x[column])))
            shifted = x.copy()
            shifted[column] += dx
            shifted_result = evaluate(shifted)
            jacobian[:, column] = (shifted_result.residual_vector - base) / dx
        try:
            step = np.linalg.solve(jacobian, -base)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(jacobian, -base, rcond=None)
        if np.any(~np.isfinite(step)):
            break

        accepted = False
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate_x = x + damping * step
            try:
                candidate = evaluate(candidate_x)
            except (FloatingPointError, OverflowError, ValueError):
                continue
            if (
                admissible(candidate)
                and candidate.max_abs_residual < current.max_abs_residual
            ):
                x = candidate_x
                current = candidate
                residual_history.append(current.max_abs_residual)
                step_history.append(
                    float(np.linalg.norm(damping * step, ord=np.inf))
                )
                accepted = True
                break
        if not accepted:
            break

    converged = bool(
        current.max_abs_residual <= root_tolerance and admissible(current)
    )
    if converged:
        status = "nontrivial_interior_binodal_root"
    elif not current.odf_converged:
        status = "nematic_odf_not_converged"
    elif not current.nontrivial:
        status = "trivial_interior_root_rejected"
    else:
        status = "interior_binodal_root_not_converged"
    return Chapter5InteriorBinodalRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        status=status,
    )


def continue_chapter5_interior_binodal(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_path: tuple[np.ndarray, ...],
    initial_root: Chapter5InteriorBinodalRoot,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    root_tolerance: float = 1e-7,
    max_iterations: int = 16,
    finite_difference_step: float = 1e-4,
    azimuth_points: int = 192,
    nontrivial_tolerance: float = 1e-4,
    minimum_nematic_order_parameter: float = 0.05,
) -> Chapter5InteriorBinodalContinuation:
    """Continue an interior root over a prescribed parent-density path."""

    if len(parent_path) == 0:
        raise ValueError("parent_path must contain at least one density vector")
    if not initial_root.converged:
        raise ValueError("initial_root must be converged")
    lengths = np.asarray(lengths, dtype=float)
    current = initial_root
    points = []
    for parent_values in parent_path:
        parent = np.asarray(parent_values, dtype=float)
        if parent.shape != lengths.shape:
            raise ValueError("each parent density vector must match lengths")
        previous = current.result
        fraction = previous.nematic_fraction
        current = solve_chapter5_interior_binodal_root(
            grid=grid,
            lengths=lengths,
            parent_aggregate_densities=parent,
            initial_log_nematic_aggregate_densities=np.log(
                previous.nematic_aggregate_densities
            ),
            initial_nematic_fraction_logit=float(
                np.log(fraction / (1.0 - fraction))
            ),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            shadow_seed_strength=shadow_seed_strength,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            max_iterations=max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
            nontrivial_tolerance=nontrivial_tolerance,
            minimum_nematic_order_parameter=minimum_nematic_order_parameter,
        )
        result = current.result
        isotropic_probabilities = (
            result.isotropic_aggregate_densities
            / result.isotropic.aggregate_density
        )
        nematic_probabilities = (
            result.nematic_aggregate_densities
            / result.nematic.state.aggregate_density
        )
        points.append(
            Chapter5InteriorBinodalContinuationPoint(
                parent_aggregate_densities=parent.copy(),
                root=current,
                isotropic_length_probabilities=isotropic_probabilities.copy(),
                nematic_length_probabilities=nematic_probabilities.copy(),
                enrichment_ratios=(
                    nematic_probabilities / isotropic_probabilities
                ),
                mean_length_fractionation_ratio=(
                    result.mean_length_fractionation_ratio
                ),
            )
        )
        if not current.converged:
            break

    point_tuple = tuple(points)
    converged = bool(
        len(point_tuple) == len(parent_path)
        and all(point.root.converged for point in point_tuple)
    )
    return Chapter5InteriorBinodalContinuation(
        points=point_tuple,
        max_abs_residual=float(
            max(point.root.result.max_abs_residual for point in point_tuple)
        ),
        max_abs_lever_rule_residual=float(
            max(
                point.root.result.max_abs_lever_rule_residual
                for point in point_tuple
            )
        ),
        converged=converged,
        status=(
            "interior_binodal_path_converged"
            if converged
            else "interior_binodal_path_incomplete"
        ),
    )


def diagnose_chapter5_interior_grid_refinement(
    lengths: np.ndarray,
    parent_aggregate_densities: np.ndarray,
    initial_nematic_aggregate_densities: np.ndarray,
    initial_nematic_fraction: float,
    angular_refinements: tuple[tuple[int, int], ...],
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    root_tolerance: float = 1e-7,
    root_max_iterations: int = 16,
    finite_difference_step: float = 1e-4,
) -> Chapter5InteriorGridRefinement:
    """Continue one interior root across angular discretizations."""

    if len(angular_refinements) == 0:
        raise ValueError("angular_refinements must not be empty")
    lengths = np.asarray(lengths, dtype=float)
    nematic_densities = np.asarray(
        initial_nematic_aggregate_densities,
        dtype=float,
    ).copy()
    fraction = float(initial_nematic_fraction)
    if nematic_densities.shape != lengths.shape:
        raise ValueError("initial_nematic_aggregate_densities must match lengths")
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("initial_nematic_fraction must be in (0, 1)")

    from chromonic.odf import axisymmetric_grid

    points = []
    for grid_point_values, azimuth_point_values in angular_refinements:
        grid_points = int(grid_point_values)
        azimuth_points = int(azimuth_point_values)
        if grid_points < 2:
            raise ValueError("angular grid points must be at least 2")
        if azimuth_points < 8:
            raise ValueError("azimuth points must be at least 8")
        root = solve_chapter5_interior_binodal_root(
            grid=axisymmetric_grid(num_points=grid_points),
            lengths=lengths,
            parent_aggregate_densities=parent_aggregate_densities,
            initial_log_nematic_aggregate_densities=np.log(nematic_densities),
            initial_nematic_fraction_logit=float(
                np.log(fraction / (1.0 - fraction))
            ),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            shadow_seed_strength=shadow_seed_strength,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            max_iterations=root_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )
        result = root.result
        isotropic_probabilities = (
            result.isotropic_aggregate_densities
            / result.isotropic.aggregate_density
        )
        nematic_probabilities = (
            result.nematic_aggregate_densities
            / result.nematic.state.aggregate_density
        )
        points.append(
            Chapter5InteriorGridRefinementPoint(
                grid_points=grid_points,
                azimuth_points=azimuth_points,
                root=root,
                nematic_fraction=result.nematic_fraction,
                isotropic_length_probabilities=isotropic_probabilities.copy(),
                nematic_length_probabilities=nematic_probabilities.copy(),
                mean_length_fractionation_ratio=(
                    result.mean_length_fractionation_ratio
                ),
            )
        )
        if not root.converged:
            break
        nematic_densities = result.nematic_aggregate_densities.copy()
        fraction = result.nematic_fraction

    point_tuple = tuple(points)
    fractions = np.asarray(
        [point.nematic_fraction for point in point_tuple],
        dtype=float,
    )
    ratios = np.asarray(
        [point.mean_length_fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    isotropic_compositions = np.asarray(
        [point.isotropic_length_probabilities for point in point_tuple],
        dtype=float,
    )
    nematic_compositions = np.asarray(
        [point.nematic_length_probabilities for point in point_tuple],
        dtype=float,
    )
    fraction_spread = float(np.ptp(fractions))
    ratio_spread = float(np.ptp(ratios))
    isotropic_spread = float(
        np.max(np.ptp(isotropic_compositions, axis=0))
    )
    nematic_spread = float(
        np.max(np.ptp(nematic_compositions, axis=0))
    )
    converged = bool(
        len(point_tuple) == len(angular_refinements)
        and all(point.root.converged for point in point_tuple)
    )
    stable = bool(
        converged
        and fraction_spread < 0.005
        and ratio_spread < 0.01
        and isotropic_spread < 0.005
        and nematic_spread < 0.005
    )
    return Chapter5InteriorGridRefinement(
        points=point_tuple,
        nematic_fractions=fractions,
        mean_length_fractionation_ratios=ratios,
        max_nematic_fraction_spread=fraction_spread,
        max_mean_length_fractionation_spread=ratio_spread,
        max_isotropic_composition_spread=isotropic_spread,
        max_nematic_composition_spread=nematic_spread,
        max_abs_lever_rule_residual=float(
            max(
                point.root.result.max_abs_lever_rule_residual
                for point in point_tuple
            )
        ),
        converged=converged,
        status=(
            "angular_grid_refinement_stable"
            if stable
            else "angular_grid_refinement_not_stable"
        ),
    )


def diagnose_chapter5_cloud_shadow_length_cutoff_refinement(
    geometric_ratio: float,
    length_cutoffs: tuple[int, ...],
    initial_cloud_aggregate_density: float,
    initial_shadow_aggregate_densities: np.ndarray,
    grid_points: int,
    azimuth_points: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    shadow_seed_strength: float = 4.0,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 500,
    root_tolerance: float = 1e-7,
    root_max_iterations: int = 16,
    finite_difference_step: float = 1e-4,
) -> Chapter5CloudShadowLengthCutoffRefinement:
    """Continue a geometric-parent cloud root across length cutoffs."""

    ratio = float(geometric_ratio)
    if not np.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError("geometric_ratio must be finite and in (0, 1)")
    if len(length_cutoffs) == 0:
        raise ValueError("length_cutoffs must not be empty")
    cutoffs = tuple(int(value) for value in length_cutoffs)
    if any(value < 1 for value in cutoffs):
        raise ValueError("length_cutoffs must be positive")
    if any(right <= left for left, right in zip(cutoffs, cutoffs[1:])):
        raise ValueError("length_cutoffs must be strictly increasing")
    shadow_densities = np.asarray(
        initial_shadow_aggregate_densities,
        dtype=float,
    ).copy()
    if shadow_densities.shape != (cutoffs[0],):
        raise ValueError(
            "initial_shadow_aggregate_densities must match first cutoff"
        )
    if np.any(~np.isfinite(shadow_densities)) or np.any(shadow_densities <= 0.0):
        raise ValueError("initial shadow densities must be finite and positive")
    cloud_density = float(initial_cloud_aggregate_density)
    if not np.isfinite(cloud_density) or cloud_density <= 0.0:
        raise ValueError("initial_cloud_aggregate_density must be positive")

    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=int(grid_points))
    points = []
    for cutoff in cutoffs:
        while shadow_densities.size < cutoff:
            shadow_densities = np.append(
                shadow_densities,
                shadow_densities[-1],
            )
        if shadow_densities.size != cutoff:
            raise ValueError("cutoffs must grow one retained length space")
        lengths = np.arange(1, cutoff + 1, dtype=float)
        parent = ratio ** np.arange(cutoff, dtype=float)
        parent = parent / float(np.sum(parent))
        root = solve_chapter5_cloud_shadow_root(
            grid=grid,
            lengths=lengths,
            parent_length_probabilities=parent,
            initial_log_cloud_aggregate_density=float(np.log(cloud_density)),
            initial_log_shadow_aggregate_densities=np.log(shadow_densities),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            shadow_seed_strength=shadow_seed_strength,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            max_iterations=root_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )
        result = root.result
        shadow_probabilities = (
            result.shadow_aggregate_densities
            / result.shadow.state.aggregate_density
        )
        parent_mean_length = float(np.dot(lengths, parent))
        shadow_mean_length = float(np.dot(lengths, shadow_probabilities))
        points.append(
            Chapter5CloudShadowLengthCutoffPoint(
                length_cutoff=cutoff,
                root=root,
                parent_length_probabilities=parent.copy(),
                cloud_density=result.cloud_aggregate_density,
                shadow_density=result.shadow.state.aggregate_density,
                parent_mean_length=parent_mean_length,
                shadow_mean_length=shadow_mean_length,
                mean_length_fractionation_ratio=(
                    shadow_mean_length / parent_mean_length
                ),
                longest_shadow_fraction=float(shadow_probabilities[-1]),
            )
        )
        if not root.converged:
            break
        cloud_density = result.cloud_aggregate_density
        shadow_densities = result.shadow_aggregate_densities.copy()

    point_tuple = tuple(points)
    cloud_values = np.asarray(
        [point.cloud_density for point in point_tuple],
        dtype=float,
    )
    shadow_values = np.asarray(
        [point.shadow_density for point in point_tuple],
        dtype=float,
    )
    fractionation_values = np.asarray(
        [point.mean_length_fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    tail_values = np.asarray(
        [point.longest_shadow_fraction for point in point_tuple],
        dtype=float,
    )
    spread = float(np.ptp(fractionation_values))
    tail_slopes = []
    for point in point_tuple:
        result = point.root.result
        cutoff = point.length_cutoff
        retained_lengths = np.arange(1, cutoff + 1, dtype=float)
        cloud_length_densities = (
            point.cloud_density * point.parent_length_probabilities
        )
        enrichment = (
            result.shadow_aggregate_densities / cloud_length_densities
        )
        tail_count = min(3, cutoff)
        tail_lengths = retained_lengths[-tail_count:]
        design = np.column_stack(
            [np.ones(tail_count, dtype=float), tail_lengths]
        )
        slope = np.linalg.lstsq(
            design,
            np.log(enrichment[-tail_count:]),
            rcond=None,
        )[0][1]
        tail_slopes.append(float(slope))
    tail_enrichment_slopes = np.asarray(tail_slopes, dtype=float)
    tail_log_ratio_margins = (
        np.log(ratio) + tail_enrichment_slopes
    )
    tail_effective_length_ratios = np.exp(tail_log_ratio_margins)
    converged = bool(
        len(point_tuple) == len(cutoffs)
        and all(point.root.converged for point in point_tuple)
    )
    long_tail_dominant = bool(
        converged
        and np.all(np.diff(fractionation_values) > 0.0)
        and tail_values[-1] > 0.1
        and spread > 0.1
    )
    return Chapter5CloudShadowLengthCutoffRefinement(
        geometric_ratio=ratio,
        points=point_tuple,
        cloud_densities=cloud_values,
        shadow_densities=shadow_values,
        mean_length_fractionation_ratios=fractionation_values,
        longest_shadow_fractions=tail_values,
        max_mean_length_fractionation_spread=spread,
        tail_enrichment_slopes=tail_enrichment_slopes,
        tail_log_ratio_margins=tail_log_ratio_margins,
        tail_effective_length_ratios=tail_effective_length_ratios,
        tail_normalizability_status=(
            "shadow_tail_non_normalizable_under_exponential_fit"
            if np.all(tail_log_ratio_margins > 0.0)
            else "shadow_tail_exponential_fit_inconclusive"
        ),
        converged=converged,
        status=(
            "length_cutoff_not_converged_long_tail_dominant"
            if long_tail_dominant
            else "length_cutoff_refinement_inconclusive"
        ),
    )

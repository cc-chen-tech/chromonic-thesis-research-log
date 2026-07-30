"""Full-sphere entropy theory for arbitrarily oriented rigid cylinders."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from chromonic.chapter6_spherocylinder import (
    Chapter6SpherocylinderGeometry,
    chapter6_spherocylinder_geometry,
)


@dataclass(frozen=True)
class Chapter6AlignedCellVirialBridge:
    """Low-density expansion of the thesis aligned-cylinder cell entropy."""

    cylinder_count: float
    placement_cells: float
    excluded_cells: float
    occupied_fraction: float
    exact_free_energy_over_kbt: float
    ideal_free_energy_over_kbt: float
    second_virial_free_energy_over_kbt: float
    cubic_remainder: float
    predicted_cubic_remainder: float
    cubic_remainder_ratio: float


@dataclass(frozen=True)
class Chapter6SphereQuadrature:
    """Tensor-product quadrature for the normalized full-sphere measure."""

    polar_nodes: np.ndarray
    polar_weights: np.ndarray
    azimuths: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    antipodal_indices: np.ndarray


@dataclass(frozen=True)
class Chapter6SphericalFreeEnergyState:
    """Unified homogeneous free energy for general apolar sphere ODFs."""

    quadrature: Chapter6SphereQuadrature
    geometry: Chapter6SpherocylinderGeometry
    lengths: np.ndarray
    aggregate_densities: np.ndarray
    distributions: np.ndarray
    log_distributions: np.ndarray
    beta: float
    stacking_energy: float
    rod_diameter: float
    maier_saupe_strength: float
    aggregate_density: float
    molecular_length_density: float
    apolarity_errors: np.ndarray
    orientational_entropies_per_particle: np.ndarray
    orientation_tensors: np.ndarray
    total_segment_orientation_tensor: np.ndarray
    onsager_actions: np.ndarray
    p2_actions: np.ndarray
    pair_angular_averages: np.ndarray
    pair_p2_averages: np.ndarray
    pair_excluded_volumes: np.ndarray
    stacking_free_energy_density: float
    aggregate_mixing_free_energy_density: float
    orientational_free_energy_density: float
    rod_rod_free_energy_density: float
    maier_saupe_free_energy_density: float
    free_energy_density: float


@dataclass(frozen=True)
class Chapter6SphericalODFDerivative:
    """Gauge-fixed Euler fields of the full-sphere ODF functional."""

    state: Chapter6SphericalFreeEnergyState
    ideal_fields: np.ndarray
    excluded_fields: np.ndarray
    meanfield_fields: np.ndarray
    interaction_fields: np.ndarray
    euler_fields: np.ndarray
    gauge_constants: np.ndarray
    stationarity_residuals: np.ndarray
    max_stationarity_residual: float


@dataclass(frozen=True)
class Chapter6SphericalODFRoot:
    """Backtracked fixed-count stationary root of the full-sphere equations."""

    state: Chapter6SphericalFreeEnergyState
    derivative: Chapter6SphericalODFDerivative
    free_energy_history: tuple[float, ...]
    stationarity_history: tuple[float, ...]
    accepted_mix_history: tuple[float, ...]
    iterations: int
    stationary: bool
    status: str


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _integer_at_least(value: int, minimum: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _validate_sphere_quadrature(
    quadrature: Chapter6SphereQuadrature,
) -> int:
    polar_nodes = np.asarray(quadrature.polar_nodes)
    polar_weights = np.asarray(quadrature.polar_weights)
    azimuths = np.asarray(quadrature.azimuths)
    directions = np.asarray(quadrature.directions)
    weights = np.asarray(quadrature.weights)
    antipodal = np.asarray(quadrature.antipodal_indices)
    if polar_nodes.ndim != 1 or len(polar_nodes) < 2:
        raise ValueError("quadrature polar_nodes must be a nonempty vector")
    if polar_weights.shape != polar_nodes.shape:
        raise ValueError("quadrature polar_weights must match polar_nodes")
    if (
        np.any(~np.isfinite(polar_nodes))
        or np.any(np.abs(polar_nodes) > 1.0)
        or np.any(~np.isfinite(polar_weights))
        or np.any(polar_weights <= 0.0)
        or not np.isclose(
            np.sum(polar_weights),
            1.0,
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise ValueError(
            "quadrature polar nodes and weights must define a normalized rule"
        )
    if azimuths.ndim != 1 or len(azimuths) < 2 or len(azimuths) % 2:
        raise ValueError("quadrature azimuths must have positive even length")
    if np.any(~np.isfinite(azimuths)):
        raise ValueError("quadrature azimuths must be finite")
    point_count = len(polar_nodes) * len(azimuths)
    if directions.shape != (point_count, 3):
        raise ValueError("quadrature directions have the wrong shape")
    if weights.shape != (point_count,):
        raise ValueError("quadrature weights have the wrong shape")
    if (
        np.any(~np.isfinite(directions))
        or np.any(~np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise ValueError("quadrature directions and weights must be finite")
    if not np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("quadrature weights must sum to one")
    if np.max(np.abs(np.linalg.norm(directions, axis=1) - 1.0)) > 1e-12:
        raise ValueError("quadrature directions must have unit norm")
    if antipodal.shape != (point_count,) or not np.issubdtype(
        antipodal.dtype,
        np.integer,
    ):
        raise ValueError("quadrature antipodal_indices have the wrong shape")
    if np.any(antipodal < 0) or np.any(antipodal >= point_count):
        raise ValueError("quadrature antipodal_indices are out of range")
    indices = np.arange(point_count)
    if not np.array_equal(antipodal[antipodal], indices):
        raise ValueError("quadrature antipodal map must be involutive")
    if np.max(np.abs(directions[antipodal] + directions)) > 1e-12:
        raise ValueError("quadrature antipodal directions must be opposite")
    if np.max(np.abs(weights[antipodal] - weights)) > 1e-12:
        raise ValueError("quadrature antipodal weights must match")
    return point_count


def validate_chapter6_sphere_quadrature(
    quadrature: Chapter6SphereQuadrature,
) -> int:
    """Validate a public full-sphere quadrature and return its point count."""

    return _validate_sphere_quadrature(quadrature)


def chapter6_full_sphere_quadrature(
    polar_points: int,
    azimuth_points: int,
) -> Chapter6SphereQuadrature:
    """Return a normalized full-sphere quadrature with antipodal pairing."""

    polar_count = _integer_at_least(polar_points, 2, "polar_points")
    azimuth_count = _integer_at_least(
        azimuth_points,
        2,
        "azimuth_points",
    )
    if azimuth_count % 2:
        raise ValueError("azimuth_points must be even")

    polar_nodes, raw_polar_weights = np.polynomial.legendre.leggauss(
        polar_count
    )
    polar_weights = raw_polar_weights / 2.0
    azimuths = 2.0 * np.pi * np.arange(azimuth_count) / azimuth_count
    transverse = np.sqrt(np.maximum(0.0, 1.0 - polar_nodes[:, None] ** 2))
    x = (transverse * np.cos(azimuths)[None, :]).ravel()
    y = (transverse * np.sin(azimuths)[None, :]).ravel()
    z = np.broadcast_to(
        polar_nodes[:, None],
        (polar_count, azimuth_count),
    ).ravel()
    directions = np.stack([x, y, z], axis=1)
    weights = np.broadcast_to(
        (polar_weights / azimuth_count)[:, None],
        (polar_count, azimuth_count),
    ).ravel()

    polar_indices = np.arange(polar_count)[:, None]
    azimuth_indices = np.arange(azimuth_count)[None, :]
    antipodal_indices = (
        (polar_count - 1 - polar_indices) * azimuth_count
        + (azimuth_indices + azimuth_count // 2) % azimuth_count
    ).ravel()
    return Chapter6SphereQuadrature(
        polar_nodes=polar_nodes,
        polar_weights=polar_weights,
        azimuths=azimuths,
        directions=directions,
        weights=weights,
        antipodal_indices=antipodal_indices,
    )


def _sphere_fields(
    quadrature: Chapter6SphereQuadrature,
    fields: np.ndarray,
) -> np.ndarray:
    values = np.asarray(fields, dtype=float)
    expected_points = _validate_sphere_quadrature(quadrature)
    if values.ndim != 2 or values.shape[1] != expected_points:
        raise ValueError(
            "fields must be a two-dimensional array on the sphere quadrature"
        )
    if values.shape[0] == 0 or np.any(~np.isfinite(values)):
        raise ValueError("fields must be nonempty and finite")
    return values


def chapter6_spherical_onsager_actions(
    quadrature: Chapter6SphereQuadrature,
    distributions: np.ndarray,
    block_size: int = 128,
) -> np.ndarray:
    """Apply the `|sin gamma|` kernel to arbitrary full-sphere fields."""

    fields = _sphere_fields(quadrature, distributions)
    block = _integer_at_least(block_size, 1, "block_size")
    weighted = fields * quadrature.weights[None, :]
    actions = np.empty_like(fields)
    directions = quadrature.directions
    for start in range(0, len(quadrature.weights), block):
        stop = min(start + block, len(quadrature.weights))
        cosine = np.einsum(
            "ik,jk->ij",
            directions[start:stop],
            directions,
            optimize=False,
        )
        kernel = np.sqrt(np.maximum(0.0, 1.0 - cosine**2))
        actions[:, start:stop] = np.einsum(
            "fi,bi->fb",
            weighted,
            kernel,
            optimize=False,
        )
    return actions


def chapter6_spherical_orientation_tensors(
    quadrature: Chapter6SphereQuadrature,
    distributions: np.ndarray,
) -> np.ndarray:
    """Return `int f (3 uu-I)/2 dmu_0` for each full-sphere field."""

    fields = _sphere_fields(quadrature, distributions)
    directions = quadrature.directions
    node_tensors = (
        1.5 * np.einsum("ni,nj->nij", directions, directions)
        - 0.5 * np.eye(3)[None, :, :]
    )
    return np.einsum(
        "an,n,nij->aij",
        fields,
        quadrature.weights,
        node_tensors,
    )


def chapter6_spherical_p2_pair_averages(
    orientation_tensors: np.ndarray,
) -> np.ndarray:
    """Return all pair averages of `P2(u dot u')` from orientation tensors."""

    tensors = np.asarray(orientation_tensors, dtype=float)
    if (
        tensors.ndim != 3
        or tensors.shape[1:] != (3, 3)
        or tensors.shape[0] == 0
        or np.any(~np.isfinite(tensors))
    ):
        raise ValueError("orientation_tensors must have shape (species, 3, 3)")
    return (2.0 / 3.0) * np.einsum("aij,bij->ab", tensors, tensors)


def _normalized_apolar_odfs(
    quadrature: Chapter6SphereQuadrature,
    distributions: np.ndarray,
    require_apolar: bool,
    apolar_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    values = _sphere_fields(quadrature, distributions)
    if np.any(values < 0.0):
        raise ValueError("distributions must be nonnegative")
    normalizations = np.einsum(
        "fi,i->f",
        values,
        quadrature.weights,
        optimize=False,
    )
    if np.any(normalizations <= 0.0):
        raise ValueError("each distribution must have positive support")
    normalized = values / normalizations[:, None]
    antipodal = normalized[:, quadrature.antipodal_indices]
    errors = np.max(np.abs(normalized - antipodal), axis=1)
    tolerance = float(apolar_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("apolar_tolerance must be finite and nonnegative")
    if require_apolar and np.any(errors > tolerance):
        raise ValueError("distributions must be apolar on the sphere grid")
    return normalized, errors


def _apolarize_sphere_fields(
    quadrature: Chapter6SphereQuadrature,
    fields: np.ndarray,
) -> np.ndarray:
    values = _sphere_fields(quadrature, fields)
    return 0.5 * (
        values + values[:, quadrature.antipodal_indices]
    )


def _normalized_apolar_log_odfs(
    quadrature: Chapter6SphereQuadrature,
    log_distributions: np.ndarray,
) -> np.ndarray:
    log_values = _apolarize_sphere_fields(
        quadrature,
        log_distributions,
    )
    shifts = np.max(log_values, axis=1)
    shifted = np.exp(log_values - shifts[:, None])
    shifted_normalizations = np.einsum(
        "fi,i->f",
        shifted,
        quadrature.weights,
        optimize=False,
    )
    if np.any(shifted_normalizations <= 0.0):
        raise ValueError("log distributions have no representable support")
    return log_values - (
        shifts + np.log(shifted_normalizations)
    )[:, None]


def chapter6_watson_odfs(
    quadrature: Chapter6SphereQuadrature,
    concentrations: np.ndarray,
    directors: np.ndarray,
) -> np.ndarray:
    """Return normalized apolar Watson ODFs `exp(kappa (u.n)^2)`."""

    _validate_sphere_quadrature(quadrature)
    kappas = np.asarray(concentrations, dtype=float)
    if kappas.ndim == 0:
        kappas = kappas[None]
    if (
        kappas.ndim != 1
        or len(kappas) == 0
        or np.any(~np.isfinite(kappas))
        or np.any(kappas < 0.0)
    ):
        raise ValueError("concentrations must be a nonempty nonnegative vector")
    axes = np.asarray(directors, dtype=float)
    if axes.shape == (3,):
        axes = np.broadcast_to(axes[None, :], (len(kappas), 3)).copy()
    if axes.shape != (len(kappas), 3) or np.any(~np.isfinite(axes)):
        raise ValueError("directors must contain one finite three-vector per ODF")
    scales = np.max(np.abs(axes), axis=1)
    if np.any(scales <= 0.0):
        raise ValueError("each director must have positive norm")
    axes = axes / scales[:, None]
    axes = axes / np.linalg.norm(axes, axis=1)[:, None]
    projections = np.einsum(
        "ai,ni->an",
        axes,
        quadrature.directions,
        optimize=False,
    )
    log_values = kappas[:, None] * projections**2
    log_values -= np.max(log_values, axis=1)[:, None]
    values = np.exp(log_values)
    normalizations = np.einsum(
        "fi,i->f",
        values,
        quadrature.weights,
        optimize=False,
    )
    return values / normalizations[:, None]


def evaluate_chapter6_spherical_free_energy(
    quadrature: Chapter6SphereQuadrature,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    distributions: np.ndarray,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    maier_saupe_strength: float = 0.0,
    require_apolar: bool = True,
    apolar_tolerance: float = 1e-12,
    kernel_block_size: int = 128,
) -> Chapter6SphericalFreeEnergyState:
    """Evaluate the full-sphere second-virial Onsager-Maier-Saupe functional."""

    lengths = np.asarray(lengths, dtype=float)
    densities = np.asarray(aggregate_densities, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if densities.shape != lengths.shape:
        raise ValueError("aggregate_densities must match lengths")
    if np.any(~np.isfinite(densities)) or np.any(densities < 0.0):
        raise ValueError("aggregate_densities must be finite and nonnegative")
    if not np.any(densities > 0.0):
        raise ValueError("at least one aggregate density must be positive")
    beta = _positive(beta, "beta")
    diameter = _positive(rod_diameter, "rod_diameter")
    stacking = float(stacking_energy)
    if not np.isfinite(stacking):
        raise ValueError("stacking_energy must be finite")
    strength = float(maier_saupe_strength)
    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("maier_saupe_strength must be finite and nonnegative")

    normalized, apolarity_errors = _normalized_apolar_odfs(
        quadrature,
        distributions,
        require_apolar=require_apolar,
        apolar_tolerance=apolar_tolerance,
    )
    if normalized.shape[0] != len(lengths):
        raise ValueError("distributions must contain one ODF per length")
    geometry = chapter6_spherocylinder_geometry(
        lengths=lengths,
        rod_diameter=diameter,
        solvent_diameter=0.0,
    )
    onsager_actions = chapter6_spherical_onsager_actions(
        quadrature,
        normalized,
        block_size=kernel_block_size,
    )
    onsager_actions = _apolarize_sphere_fields(
        quadrature,
        onsager_actions,
    )
    weighted_odfs = normalized * quadrature.weights[None, :]
    pair_angular = np.einsum(
        "fi,gi->fg",
        weighted_odfs,
        onsager_actions,
        optimize=False,
    )
    pair_angular = 0.5 * (pair_angular + pair_angular.T)
    tensors = chapter6_spherical_orientation_tensors(
        quadrature,
        normalized,
    )
    pair_p2 = chapter6_spherical_p2_pair_averages(tensors)
    directions = quadrature.directions
    node_tensors = (
        1.5 * np.einsum("ni,nj->nij", directions, directions)
        - 0.5 * np.eye(3)[None, :, :]
    )
    p2_actions = (2.0 / 3.0) * np.einsum(
        "nij,aij->an",
        node_tensors,
        tensors,
    )
    p2_actions = _apolarize_sphere_fields(quadrature, p2_actions)

    aggregate_density = float(np.sum(densities))
    molecular_density = float(np.dot(densities, lengths))
    segment_weights = densities * lengths
    total_tensor = np.einsum("a,aij->ij", segment_weights, tensors)
    total_tensor /= molecular_density
    positive_support = normalized > 0.0
    log_odfs = np.full_like(normalized, -np.inf)
    log_odfs[positive_support] = np.log(normalized[positive_support])
    entropy_integrands = np.zeros_like(normalized)
    entropy_integrands[positive_support] = (
        normalized[positive_support] * log_odfs[positive_support]
    )
    orientational_entropies = np.sum(
        quadrature.weights[None, :] * entropy_integrands,
        axis=1,
    )
    entropy_scales = np.sum(
        np.abs(quadrature.weights[None, :] * entropy_integrands),
        axis=1,
    )
    entropy_allowances = (
        128.0 * np.finfo(float).eps * np.maximum(1.0, entropy_scales)
    )
    if np.any(orientational_entropies < -entropy_allowances):
        raise ValueError("orientational relative entropy must be nonnegative")
    orientational_entropies = np.where(
        np.abs(orientational_entropies) <= entropy_allowances,
        0.0,
        orientational_entropies,
    )
    pair_excluded = (
        geometry.rod_pair_orientation_independent
        + geometry.angular_pair_prefactors * pair_angular
    )

    stacking_term = beta * stacking * aggregate_density
    positive_densities = densities > 0.0
    aggregate_mixing = float(
        np.sum(
            densities[positive_densities]
            * (np.log(densities[positive_densities]) - 1.0)
        )
    )
    orientational = float(np.dot(densities, orientational_entropies))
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
    meanfield = float(
        -0.5
        * strength
        * np.einsum(
            "i,ij,j->",
            segment_weights,
            pair_p2,
            segment_weights,
            optimize=False,
        )
    )
    total = stacking_term + aggregate_mixing + orientational + rod_rod + meanfield
    return Chapter6SphericalFreeEnergyState(
        quadrature=quadrature,
        geometry=geometry,
        lengths=lengths.copy(),
        aggregate_densities=densities.copy(),
        distributions=normalized,
        log_distributions=log_odfs,
        beta=beta,
        stacking_energy=stacking,
        rod_diameter=diameter,
        maier_saupe_strength=strength,
        aggregate_density=aggregate_density,
        molecular_length_density=molecular_density,
        apolarity_errors=apolarity_errors,
        orientational_entropies_per_particle=orientational_entropies,
        orientation_tensors=tensors,
        total_segment_orientation_tensor=total_tensor,
        onsager_actions=onsager_actions,
        p2_actions=p2_actions,
        pair_angular_averages=pair_angular,
        pair_p2_averages=pair_p2,
        pair_excluded_volumes=pair_excluded,
        stacking_free_energy_density=float(stacking_term),
        aggregate_mixing_free_energy_density=aggregate_mixing,
        orientational_free_energy_density=orientational,
        rod_rod_free_energy_density=rod_rod,
        maier_saupe_free_energy_density=meanfield,
        free_energy_density=float(total),
    )


def evaluate_chapter6_spherical_odf_derivative(
    state: Chapter6SphericalFreeEnergyState,
) -> Chapter6SphericalODFDerivative:
    """Evaluate the analytic fixed-density derivative with ODF gauges removed."""

    distributions = state.distributions
    inactive = state.aggregate_densities == 0.0
    active = ~inactive
    if np.any(~np.isfinite(state.log_distributions[active])):
        raise ValueError("ODF derivative requires finite log distributions")
    ideal_fields = np.zeros_like(state.log_distributions)
    ideal_fields[active] = state.log_distributions[active] + 1.0
    excluded_fields = np.einsum(
        "b,ab,bn->an",
        state.aggregate_densities,
        state.geometry.angular_pair_prefactors,
        state.onsager_actions,
    )
    segment_p2_field = np.einsum(
        "b,bn->n",
        state.aggregate_densities * state.lengths,
        state.p2_actions,
    )
    meanfield_fields = (
        -state.maier_saupe_strength
        * state.lengths[:, None]
        * segment_p2_field[None, :]
    )
    interaction_fields = excluded_fields + meanfield_fields
    euler_fields = ideal_fields + interaction_fields
    euler_fields[inactive] = 0.0
    gauges = np.sum(
        state.quadrature.weights[None, :]
        * distributions
        * euler_fields,
        axis=1,
    )
    residuals = euler_fields - gauges[:, None]
    residuals[inactive] = 0.0
    return Chapter6SphericalODFDerivative(
        state=state,
        ideal_fields=ideal_fields,
        excluded_fields=excluded_fields,
        meanfield_fields=meanfield_fields,
        interaction_fields=interaction_fields,
        euler_fields=euler_fields,
        gauge_constants=gauges,
        stationarity_residuals=residuals,
        max_stationarity_residual=float(np.max(np.abs(residuals))),
    )


def solve_chapter6_spherical_odfs(
    quadrature: Chapter6SphereQuadrature,
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    initial_distributions: np.ndarray,
    beta: float,
    stacking_energy: float,
    rod_diameter: float,
    maier_saupe_strength: float = 0.0,
    tolerance: float = 1e-9,
    max_iterations: int = 200,
    initial_mix: float = 0.2,
    minimum_mix: float = 1e-7,
    kernel_block_size: int = 128,
) -> Chapter6SphericalODFRoot:
    """Solve the full-sphere fixed-count ODF equations with backtracking."""

    raw_initial = np.asarray(initial_distributions, dtype=float)
    if np.any(~np.isfinite(raw_initial)) or np.any(raw_initial <= 0.0):
        raise ValueError("initial_distributions must have strictly positive support")
    solver_densities = np.asarray(aggregate_densities, dtype=float)
    if np.any(~np.isfinite(solver_densities)) or np.any(
        solver_densities <= 0.0
    ):
        raise ValueError(
            "solver aggregate_densities must be finite and strictly positive"
        )
    tolerance = _positive(tolerance, "tolerance")
    iterations_limit = _integer_at_least(
        max_iterations,
        1,
        "max_iterations",
    )
    mix = float(initial_mix)
    minimum = float(minimum_mix)
    if not np.isfinite(mix) or not 0.0 < mix <= 1.0:
        raise ValueError("initial_mix must be finite and in (0, 1]")
    if not np.isfinite(minimum) or not 0.0 < minimum <= mix:
        raise ValueError("minimum_mix must be finite and in (0, initial_mix]")

    arguments = dict(
        quadrature=quadrature,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        beta=beta,
        stacking_energy=stacking_energy,
        rod_diameter=rod_diameter,
        maier_saupe_strength=maier_saupe_strength,
        kernel_block_size=kernel_block_size,
    )
    initial_log = _normalized_apolar_log_odfs(
        quadrature,
        np.log(raw_initial),
    )

    def evaluate_log_state(log_distributions: np.ndarray):
        normalized_log = _normalized_apolar_log_odfs(
            quadrature,
            log_distributions,
        )
        linear = np.exp(normalized_log)
        state_from_linear = evaluate_chapter6_spherical_free_energy(
            distributions=linear,
            **arguments,
        )
        represented_normalizations = np.einsum(
            "fi,i->f",
            linear,
            quadrature.weights,
            optimize=False,
        )
        represented_log = normalized_log - np.log(
            represented_normalizations
        )[:, None]
        return replace(
            state_from_linear,
            log_distributions=represented_log,
        )

    state = evaluate_log_state(initial_log)
    derivative = evaluate_chapter6_spherical_odf_derivative(state)
    free_energy_history = [state.free_energy_density]
    stationarity_history = [derivative.max_stationarity_residual]
    accepted_mix_history: list[float] = []

    for _ in range(iterations_limit):
        if derivative.max_stationarity_residual <= tolerance:
            return Chapter6SphericalODFRoot(
                state=state,
                derivative=derivative,
                free_energy_history=tuple(free_energy_history),
                stationarity_history=tuple(stationarity_history),
                accepted_mix_history=tuple(accepted_mix_history),
                iterations=len(accepted_mix_history),
                stationary=True,
                status="stationary",
            )

        log_target = _normalized_apolar_log_odfs(
            quadrature,
            -derivative.interaction_fields,
        )
        log_current = state.log_distributions
        trial_mix = mix
        accepted = None
        energy_tolerance = 64.0 * np.finfo(float).eps * max(
            1.0,
            abs(state.free_energy_density),
        )
        while trial_mix >= minimum:
            trial_log = (
                (1.0 - trial_mix) * log_current
                + trial_mix * log_target
            )
            trial_log = _normalized_apolar_log_odfs(
                quadrature,
                trial_log,
            )
            candidate = evaluate_log_state(trial_log)
            if (
                candidate.free_energy_density
                <= state.free_energy_density + energy_tolerance
            ):
                accepted = candidate
                break
            trial_mix *= 0.5

        if accepted is None:
            return Chapter6SphericalODFRoot(
                state=state,
                derivative=derivative,
                free_energy_history=tuple(free_energy_history),
                stationarity_history=tuple(stationarity_history),
                accepted_mix_history=tuple(accepted_mix_history),
                iterations=len(accepted_mix_history),
                stationary=False,
                status="free_energy_backtracking_failed",
            )

        state = accepted
        derivative = evaluate_chapter6_spherical_odf_derivative(state)
        accepted_mix_history.append(float(trial_mix))
        free_energy_history.append(state.free_energy_density)
        stationarity_history.append(derivative.max_stationarity_residual)

    return Chapter6SphericalODFRoot(
        state=state,
        derivative=derivative,
        free_energy_history=tuple(free_energy_history),
        stationarity_history=tuple(stationarity_history),
        accepted_mix_history=tuple(accepted_mix_history),
        iterations=len(accepted_mix_history),
        stationary=False,
        status="maximum_iterations_reached",
    )


def chapter6_aligned_cell_virial_bridge(
    cylinder_count: float,
    placement_cells: float,
    excluded_cells: float,
) -> Chapter6AlignedCellVirialBridge:
    """Return the exact Chapter 6 cell free energy and its virial limit."""

    count = _positive(cylinder_count, "cylinder_count")
    placements = _positive(placement_cells, "placement_cells")
    excluded = _positive(excluded_cells, "excluded_cells")
    occupied = count * excluded / placements
    if occupied >= 1.0:
        raise ValueError("remaining placement fraction must be positive")

    ideal = count * (np.log(count / placements) - 1.0)
    second_virial = ideal + count**2 * excluded / (2.0 * placements)
    second_correction = 0.5 * count * occupied
    predicted_cubic = second_correction * occupied / 3.0
    scale = placements / excluded
    if occupied < 1e-3:
        remainder = 0.0
        term = predicted_cubic
        cubic_ratio = 0.0
        ratio_term = 1.0
        for order in range(3, 1000):
            remainder += term
            cubic_ratio += ratio_term
            if term <= np.finfo(float).eps * remainder:
                break
            recurrence = occupied * (order - 1.0) / (order + 1.0)
            term *= recurrence
            ratio_term *= recurrence
        correction = second_correction + remainder
    else:
        dimensionless_correction = (
            (1.0 - occupied) * np.log1p(-occupied) + occupied
        )
        dimensionless_remainder = (
            dimensionless_correction - 0.5 * occupied**2
        )
        remainder = scale * dimensionless_remainder
        correction = scale * dimensionless_correction
        cubic_ratio = remainder / predicted_cubic
    exact = ideal + correction
    return Chapter6AlignedCellVirialBridge(
        cylinder_count=count,
        placement_cells=placements,
        excluded_cells=excluded,
        occupied_fraction=float(occupied),
        exact_free_energy_over_kbt=float(exact),
        ideal_free_energy_over_kbt=float(ideal),
        second_virial_free_energy_over_kbt=float(second_virial),
        cubic_remainder=float(remainder),
        predicted_cubic_remainder=float(predicted_cubic),
        cubic_remainder_ratio=float(cubic_ratio),
    )

"""Real-spherical-harmonic annealed WLC closure on the full sphere."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc import _orthogonal_similarity_transform
from chromonic.chapter6_spherical_entropy import (
    Chapter6SphereQuadrature,
    validate_chapter6_sphere_quadrature,
)
from chromonic.odf import onsager_legendre_eigenvalue


@dataclass(frozen=True)
class Chapter6SphericalWLCBasis:
    """Complete even-degree real spherical-harmonic Galerkin basis."""

    maximum_degree: int
    quadrature: Chapter6SphereQuadrature
    mode_degrees: np.ndarray
    mode_orders: np.ndarray
    basis_values: np.ndarray
    gram_matrix: np.ndarray
    gaunt_tensors: np.ndarray
    onsager_eigenvalues: np.ndarray
    axisymmetric_indices: np.ndarray
    gram_error: float


@dataclass(frozen=True)
class Chapter6SphericalWLCPropagator:
    """Finite-modal full-sphere WLC transfer spectrum and segment modes."""

    basis: Chapter6SphericalWLCBasis
    lengths: np.ndarray
    field_coefficients: np.ndarray
    persistence_length: float
    generator: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    log_partition_factors: np.ndarray
    segment_harmonic_coefficients: np.ndarray
    dominant_eigenvalue: float


@dataclass(frozen=True)
class Chapter6SphericalWLCPopulation:
    """Exact all-integer-length population for one full-sphere WLC spectrum."""

    propagator: Chapter6SphericalWLCPropagator
    lambda_effective: float
    amplitude: float
    aggregate_density: float
    molecular_density: float
    second_length_moment: float
    molecular_harmonic_densities: np.ndarray
    segment_harmonic_coefficients: np.ndarray
    mean_length: float
    tail_exponent: float
    dominant_ratio: float


@dataclass(frozen=True)
class Chapter6SphericalWLCGeometry:
    """Quadratic excluded-volume coefficients for one aggregate fluid."""

    aggregate_molecular_coefficient: float
    aggregate_aggregate_coefficient: float
    angular_excluded_scale: float


@dataclass(frozen=True)
class Chapter6SphericalWLCPhaseState:
    """Unified thermodynamic ledger for one full-sphere annealed WLC phase."""

    basis: Chapter6SphericalWLCBasis
    propagator: Chapter6SphericalWLCPropagator
    population: Chapter6SphericalWLCPopulation
    geometry: Chapter6SphericalWLCGeometry
    beta: float
    stacking_energy: float
    maier_saupe_strength: float
    target_molecular_density: float
    field_coefficients: np.ndarray
    lambda_effective: float
    physical_lambda: float
    constant_segment_field: float
    segment_harmonic_coefficients: np.ndarray
    second_rank_order_norm: float
    ideal_stacking_free_energy_density: float
    orientation_independent_hard_free_energy_density: float
    angular_hard_free_energy_density: float
    hard_free_energy_density: float
    maier_saupe_free_energy_density: float
    free_energy_density: float
    virial_osmotic_pressure: float
    legendre_osmotic_pressure: float
    pressure_identity_error: float


@dataclass(frozen=True)
class Chapter6SphericalWLCPhaseResidual:
    """Activity and all-mode Euler residuals of one full-sphere WLC phase."""

    state: Chapter6SphericalWLCPhaseState
    activity_residual: float
    field_residuals: np.ndarray
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6SphericalWLCPhaseRoot:
    """Damped-Newton stationary root of the full-sphere WLC equations."""

    result: Chapter6SphericalWLCPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    stationary: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCReducedState:
    """Fixed-density WLC trial state after scalar activity elimination."""

    result: Chapter6SphericalWLCPhaseResidual
    lower_lambda: float
    upper_lambda: float
    iterations: int
    activity_closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCReducedHessian:
    """Fixed-density reduced-free-energy Hessian at one stationary root."""

    source: Chapter6SphericalWLCPhaseResidual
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
class Chapter6SphericalWLCAxisymmetricStability:
    """Signed-m stability blocks and rotational Goldstone classification."""

    reduced_hessian: Chapter6SphericalWLCReducedHessian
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
class Chapter6SphericalWLCGeneralizedStability:
    """Susceptibility-normalized stability after quotienting rotations."""

    source: Chapter6SphericalWLCAxisymmetricStability
    susceptibility_metric: np.ndarray
    susceptibility_eigenvalues: np.ndarray
    susceptibility_condition_number: float
    susceptibility_symmetry_error: float
    susceptibility_reconstruction_error: float
    whitened_hessian: np.ndarray
    physical_generalized_eigenvalues: np.ndarray
    generalized_goldstone_curvatures: np.ndarray
    generalized_goldstone_residuals: np.ndarray
    generalized_goldstone_subspace_overlap: float
    generalized_reconstruction_error: float
    minimum_physical_curvature: float
    susceptibility_tolerance: float
    reconstruction_tolerance: float
    curvature_tolerance: float
    locally_stable: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCTerminalCurvature:
    """Activity-eliminated response in the signed terminal harmonic pair."""

    source: Chapter6SphericalWLCPhaseResidual
    perturbation_size: float
    maximum_degree: int
    signed_orders: tuple[int, int]
    field_indices: np.ndarray
    segment_responses: np.ndarray
    residual_responses: np.ndarray
    raw_curvatures: np.ndarray
    normalized_curvatures: np.ndarray
    density_ratios: np.ndarray
    segment_pair_error: float
    residual_pair_error: float
    raw_pair_error: float
    normalized_pair_error: float
    density_ratio_pair_error: float
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCCompetition:
    """Sampled stationary roots and reduced-free-energy stability diagnostics."""

    roots: tuple[Chapter6SphericalWLCPhaseRoot, ...]
    stationary_indices: tuple[int, ...]
    distinct_stationary_indices: tuple[int, ...]
    degree_norms: np.ndarray
    reduced_hessians: np.ndarray
    reduced_hessian_eigenvalues: np.ndarray
    reduced_hessian_symmetry_errors: np.ndarray
    minimum_tested_curvatures: np.ndarray
    curvature_tolerance: float
    preferred_index: int
    preferred_root: Chapter6SphericalWLCPhaseRoot
    sampled_preferred: bool
    tested_local_minimum: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCCoexistenceResidual:
    """Equal-multiplier isotropic-nematic pressure mismatch."""

    isotropic: Chapter6SphericalWLCPhaseResidual
    nematic: Chapter6SphericalWLCPhaseRoot
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    nematic_order_parameter: float
    tails_normalizable: bool
    sampled_preferred: bool
    tested_local_minimum: bool


@dataclass(frozen=True)
class Chapter6SphericalWLCBranchPoint:
    """One sampled ordered density paired to an equal-multiplier isotropic state."""

    requested_nematic_molecular_density: float
    competition: Chapter6SphericalWLCCompetition | None
    nematic: Chapter6SphericalWLCPhaseRoot | None
    isotropic: Chapter6SphericalWLCPhaseResidual | None
    residual: Chapter6SphericalWLCCoexistenceResidual | None
    valid: bool
    status: str
    branch_signature: np.ndarray | None = None
    branch_signature_step: float = float("nan")


@dataclass(frozen=True)
class Chapter6SphericalWLCBracketScan:
    """Pressure-sign scan over an unbroken ordered full-sphere WLC branch."""

    points: tuple[Chapter6SphericalWLCBranchPoint, ...]
    valid_points: tuple[Chapter6SphericalWLCBranchPoint, ...]
    pressure_sign_change_indices: tuple[tuple[int, int], ...]
    pressure_bracket_found: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCCoexistenceRoot:
    """Branch-preserving pressure root after physical-multiplier elimination."""

    result: Chapter6SphericalWLCCoexistenceResidual
    pressure_residual_history: tuple[float, ...]
    nematic_density_bracket_history: tuple[tuple[float, float], ...]
    branch_signature_step_history: tuple[float, ...]
    max_branch_signature_step: float
    iterations: int
    converged: bool
    status: str


@dataclass(frozen=True)
class Chapter6SphericalWLCLengthFractionation:
    """Explicit phase length laws and exact-moment reconstruction diagnostics."""

    lengths: np.ndarray
    isotropic_number_densities: np.ndarray
    nematic_number_densities: np.ndarray
    isotropic_aggregate_fractions: np.ndarray
    nematic_aggregate_fractions: np.ndarray
    isotropic_molecular_fractions: np.ndarray
    nematic_molecular_fractions: np.ndarray
    enrichment_ratios: np.ndarray
    first_enriched_length: int | None
    mean_length_ratio: float
    tail_enrichment_exponent: float
    isotropic_aggregate_reconstruction_error: float
    nematic_aggregate_reconstruction_error: float
    isotropic_molecular_reconstruction_error: float
    nematic_molecular_reconstruction_error: float


@dataclass(frozen=True)
class Chapter6SphericalWLCLeverRule:
    """Molecular-density lever rule across one full-sphere WLC tie line."""

    parent_molecular_density: float
    isotropic_molecular_density: float
    nematic_molecular_density: float
    isotropic_volume_fraction: float
    nematic_volume_fraction: float
    reconstructed_parent_molecular_density: float
    reconstruction_error: float


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _readonly_integer(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=int, copy=True)
    result.setflags(write=False)
    return result


def _real_normalized_spherical_harmonic(
    degree: int,
    order: int,
    polar_nodes: np.ndarray,
    azimuths: np.ndarray,
) -> np.ndarray:
    magnitude = abs(int(order))
    coefficients = np.zeros(degree + 1, dtype=float)
    coefficients[degree] = 1.0
    derivative = np.polynomial.legendre.legder(coefficients, m=magnitude)
    associated = (
        (-1.0) ** magnitude
        * np.maximum(0.0, 1.0 - polar_nodes**2) ** (0.5 * magnitude)
        * np.polynomial.legendre.legval(polar_nodes, derivative)
    )
    log_ratio = math.lgamma(degree - magnitude + 1.0) - math.lgamma(
        degree + magnitude + 1.0
    )
    normalization = math.sqrt((2.0 * degree + 1.0) * math.exp(log_ratio))
    if magnitude:
        normalization *= math.sqrt(2.0)
    polar_part = normalization * associated[:, None]
    if order > 0:
        azimuth_part = np.cos(magnitude * azimuths)[None, :]
    elif order < 0:
        azimuth_part = np.sin(magnitude * azimuths)[None, :]
    else:
        azimuth_part = np.ones((1, len(azimuths)))
    return (polar_part * azimuth_part).ravel()


def chapter6_real_apolar_wlc_basis(
    maximum_degree: int,
    quadrature: Chapter6SphereQuadrature,
) -> Chapter6SphericalWLCBasis:
    """Build all real `(l,m)` modes for even `l` under `dOmega/(4 pi)`."""

    if isinstance(maximum_degree, (bool, np.bool_)) or not isinstance(
        maximum_degree,
        (int, np.integer),
    ):
        raise TypeError("maximum_degree must be an integer")
    cutoff = int(maximum_degree)
    if cutoff < 0 or cutoff % 2:
        raise ValueError("maximum_degree must be a nonnegative even integer")
    validate_chapter6_sphere_quadrature(quadrature)
    if (
        len(quadrature.polar_nodes) < 2 * cutoff + 2
        or len(quadrature.azimuths) < 4 * cutoff + 2
    ):
        raise ValueError("sphere quadrature is underresolved for maximum_degree")

    degrees: list[int] = []
    orders: list[int] = []
    values: list[np.ndarray] = []
    for degree in range(0, cutoff + 1, 2):
        for order in range(-degree, degree + 1):
            degrees.append(degree)
            orders.append(order)
            values.append(
                _real_normalized_spherical_harmonic(
                    degree,
                    order,
                    quadrature.polar_nodes,
                    quadrature.azimuths,
                )
            )
    mode_degrees = np.asarray(degrees, dtype=int)
    mode_orders = np.asarray(orders, dtype=int)
    basis_values = np.asarray(values, dtype=float)
    gram = np.einsum(
        "ax,bx,x->ab",
        basis_values,
        basis_values,
        quadrature.weights,
        optimize=True,
    )
    gram_error = float(np.max(np.abs(gram - np.eye(len(mode_degrees)))))
    if gram_error > 2e-10:
        raise ValueError("sphere quadrature is underresolved for harmonic Gram matrix")
    gaunt = np.einsum(
        "cx,ax,bx,x->cab",
        basis_values,
        basis_values,
        basis_values,
        quadrature.weights,
        optimize=True,
    )
    eigenvalues = np.array(
        [onsager_legendre_eigenvalue(int(degree)) for degree in mode_degrees]
    )
    return Chapter6SphericalWLCBasis(
        maximum_degree=cutoff,
        quadrature=quadrature,
        mode_degrees=mode_degrees,
        mode_orders=mode_orders,
        basis_values=basis_values,
        gram_matrix=gram,
        gaunt_tensors=gaunt,
        onsager_eigenvalues=eigenvalues,
        axisymmetric_indices=np.flatnonzero(mode_orders == 0),
        gram_error=gram_error,
    )


def _shifted_divided_difference(
    eigenvalues: np.ndarray,
    contour_length: float,
    dominant: float,
) -> np.ndarray:
    left = eigenvalues[:, None]
    right = eigenvalues[None, :]
    gaps = np.abs(left - right)
    upper = np.maximum(left, right)
    shifted_upper = np.exp(contour_length * (upper - dominant))
    nonzero = gaps > 0.0
    ratios = np.empty_like(gaps)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled_gaps = contour_length * gaps
    np.divide(
        -np.expm1(-scaled_gaps),
        gaps,
        out=ratios,
        where=nonzero,
    )
    ratios[~nonzero] = contour_length
    result = shifted_upper * ratios
    return result


def evaluate_chapter6_spherical_wlc_propagator(
    basis: Chapter6SphericalWLCBasis,
    lengths: np.ndarray,
    field_coefficients: np.ndarray,
    persistence_length: float,
) -> Chapter6SphericalWLCPropagator:
    """Evaluate the real-harmonic WLC transfer matrix and segment modes."""

    contour_lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field_coefficients, dtype=float)
    if contour_lengths.ndim != 1 or len(contour_lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(contour_lengths)) or np.any(contour_lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(contour_lengths) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    expected_fields = len(basis.mode_degrees) - 1
    if field.shape != (expected_fields,) or np.any(~np.isfinite(field)):
        raise ValueError(
            "field_coefficients must contain every finite nonconstant mode"
        )
    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    diffusion = -basis.mode_degrees * (basis.mode_degrees + 1.0) / (
        2.0 * persistence
    )
    multiplication = np.einsum(
        "c,cab->ab",
        field,
        basis.gaunt_tensors[1:],
        optimize=True,
    )
    generator = np.diag(diffusion) - multiplication
    generator = 0.5 * (generator + generator.T)
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    initial = np.zeros(len(basis.mode_degrees), dtype=float)
    initial[0] = 1.0
    projections = np.dot(eigenvectors.T, initial)
    dominant = float(eigenvalues[-1])
    transformed_perturbations = np.array(
        [
            _orthogonal_similarity_transform(eigenvectors, -tensor)
            for tensor in basis.gaunt_tensors
        ]
    )
    log_partitions = np.empty(len(contour_lengths), dtype=float)
    segment_modes = np.empty(
        (len(contour_lengths), len(basis.mode_degrees)),
        dtype=float,
    )
    for row, contour_length in enumerate(contour_lengths):
        shifted = np.exp(contour_length * (eigenvalues - dominant))
        scaled_partition = float(np.dot(projections**2, shifted))
        if not np.isfinite(scaled_partition) or scaled_partition <= 0.0:
            raise ValueError("shifted WLC partition factor is not positive")
        log_partitions[row] = (
            contour_length * dominant + np.log(scaled_partition)
        )
        divided = _shifted_divided_difference(
            eigenvalues,
            float(contour_length),
            dominant,
        )
        for mode, perturbation in enumerate(transformed_perturbations):
            derivative = float(
                np.dot(
                    projections,
                    np.dot(divided * perturbation, projections),
                )
            )
            segment_modes[row, mode] = (
                -derivative / (scaled_partition * contour_length)
            )
    if np.any(~np.isfinite(segment_modes)):
        raise ValueError("WLC segment harmonic coefficients are not finite")
    return Chapter6SphericalWLCPropagator(
        basis=basis,
        lengths=contour_lengths.copy(),
        field_coefficients=field.copy(),
        persistence_length=persistence,
        generator=generator,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        log_partition_factors=log_partitions,
        segment_harmonic_coefficients=segment_modes,
        dominant_eigenvalue=dominant,
    )


def _spectral_geometric_moments(
    exponents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratios = np.exp(exponents)
    denominators = -np.expm1(exponents)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        counts = ratios / denominators
        masses = ratios / denominators**2
        second = ratios * (1.0 + ratios) / denominators**3
    if not all(
        np.all(np.isfinite(moment)) for moment in (counts, masses, second)
    ):
        raise ValueError("annealed WLC spectral moments are not representable")
    return counts, masses, second


def _spectral_geometric_divided_difference(
    exponents: np.ndarray,
) -> np.ndarray:
    counts, _, _ = _spectral_geometric_moments(exponents)
    gaps = exponents[:, None] - exponents[None, :]
    pole_distance = np.minimum(
        np.abs(exponents[:, None]),
        np.abs(exponents[None, :]),
    )
    near = np.abs(gaps) <= np.sqrt(np.finfo(float).eps) * np.maximum(
        pole_distance,
        np.finfo(float).tiny,
    )
    divided = np.empty_like(gaps)
    numerator = counts[:, None] - counts[None, :]
    np.divide(numerator, gaps, out=divided, where=~near)
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    _, midpoint_masses, _ = _spectral_geometric_moments(midpoint[near])
    divided[near] = midpoint_masses
    return divided


def evaluate_chapter6_spherical_wlc_population(
    propagator: Chapter6SphericalWLCPropagator,
    molecular_density: float,
    lambda_effective: float,
) -> Chapter6SphericalWLCPopulation:
    """Sum every integer aggregate length through the transfer resolvent."""

    density = float(molecular_density)
    multiplier = float(lambda_effective)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(multiplier):
        raise ValueError("lambda_effective must be finite")
    exponents = propagator.eigenvalues - multiplier
    tail_exponent = float(np.max(exponents))
    if tail_exponent >= 0.0:
        raise ValueError("the annealed WLC spectrum must be normalizable")
    counts, masses, second = _spectral_geometric_moments(exponents)
    projections = propagator.eigenvectors[0, :]
    projection_weights = projections**2
    raw_aggregate = float(np.dot(projection_weights, counts))
    raw_molecular = float(np.dot(projection_weights, masses))
    raw_second = float(np.dot(projection_weights, second))
    if (
        not np.isfinite(raw_aggregate)
        or not np.isfinite(raw_molecular)
        or not np.isfinite(raw_second)
        or raw_aggregate <= 0.0
        or raw_molecular <= 0.0
        or raw_second <= 0.0
    ):
        raise ValueError("annealed WLC projected moments are not representable")
    amplitude = float(density / raw_molecular)
    with np.errstate(over="ignore", invalid="ignore"):
        aggregate_density = float(amplitude * raw_aggregate)
        second_moment = float(amplitude * raw_second)
    if (
        not np.isfinite(amplitude)
        or not np.isfinite(aggregate_density)
        or not np.isfinite(second_moment)
    ):
        raise ValueError("activity-scaled WLC moments are not representable")
    divided = _spectral_geometric_divided_difference(exponents)
    molecular_modes = np.empty(
        len(propagator.basis.mode_degrees),
        dtype=float,
    )
    for mode, tensor in enumerate(propagator.basis.gaunt_tensors):
        transformed = _orthogonal_similarity_transform(
            propagator.eigenvectors,
            tensor,
        )
        molecular_modes[mode] = amplitude * np.einsum(
            "i,j,ij,ij->",
            projections,
            projections,
            divided,
            transformed,
            optimize=True,
        )
    if np.any(~np.isfinite(molecular_modes)):
        raise ValueError("annealed WLC harmonic moments are not representable")
    if not np.isclose(
        molecular_modes[0],
        density,
        rtol=3e-12,
        atol=3e-14,
    ):
        raise RuntimeError("the spherical WLC constant-mode mass did not close")
    return Chapter6SphericalWLCPopulation(
        propagator=propagator,
        lambda_effective=multiplier,
        amplitude=amplitude,
        aggregate_density=aggregate_density,
        molecular_density=density,
        second_length_moment=second_moment,
        molecular_harmonic_densities=molecular_modes,
        segment_harmonic_coefficients=molecular_modes / density,
        mean_length=float(density / aggregate_density),
        tail_exponent=tail_exponent,
        dominant_ratio=float(np.exp(tail_exponent)),
    )


def _validate_geometry(
    geometry: Chapter6SphericalWLCGeometry,
) -> Chapter6SphericalWLCGeometry:
    coefficients = np.array(
        [
            geometry.aggregate_molecular_coefficient,
            geometry.aggregate_aggregate_coefficient,
            geometry.angular_excluded_scale,
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(coefficients)) or np.any(coefficients < 0.0):
        raise ValueError("WLC geometry coefficients must be finite and nonnegative")
    return Chapter6SphericalWLCGeometry(*coefficients.tolist())


def chapter6_spherical_wlc_geometry(
    rod_diameter: float,
) -> Chapter6SphericalWLCGeometry:
    """Return the second-virial coefficients of finite spherocylinders."""

    diameter = float(rod_diameter)
    if not np.isfinite(diameter) or diameter <= 0.0:
        raise ValueError("rod_diameter must be finite and positive")
    return Chapter6SphericalWLCGeometry(
        aggregate_molecular_coefficient=float(np.pi * diameter**2),
        aggregate_aggregate_coefficient=float(
            2.0 * np.pi * diameter**3 / 3.0
        ),
        angular_excluded_scale=diameter,
    )


def _validate_phase_controls(
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    maier_saupe_strength: float,
) -> tuple[float, float, float, float]:
    density = float(molecular_density)
    beta_value = float(beta)
    stacking = float(stacking_energy)
    meanfield = float(maier_saupe_strength)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(meanfield) or meanfield < 0.0:
        raise ValueError("maier_saupe_strength must be finite and nonnegative")
    return density, beta_value, stacking, meanfield


def evaluate_chapter6_spherical_wlc_phase_residual(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    field_coefficients: np.ndarray,
    lambda_effective: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCGeometry,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter6SphericalWLCPhaseResidual:
    """Evaluate the exact-length unified full-sphere WLC Euler equations."""

    density, beta_value, stacking, meanfield = _validate_phase_controls(
        molecular_density,
        beta,
        stacking_energy,
        maier_saupe_strength,
    )
    coefficients = _validate_geometry(geometry)
    field = np.asarray(field_coefficients, dtype=float)
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=field,
        persistence_length=persistence_length,
    )
    population = evaluate_chapter6_spherical_wlc_population(
        propagator=propagator,
        molecular_density=density,
        lambda_effective=lambda_effective,
    )
    segment_modes = population.segment_harmonic_coefficients
    aggregate_density = population.aggregate_density
    activity_residual = float(
        np.log(population.amplitude)
        + beta_value * stacking
        + coefficients.aggregate_molecular_coefficient * density
        + 2.0
        * coefficients.aggregate_aggregate_coefficient
        * aggregate_density
    )
    field_residuals = (
        field
        - 2.0
        * coefficients.angular_excluded_scale
        * density
        * basis.onsager_eigenvalues[1:]
        * segment_modes[1:]
    )
    degree_two = basis.mode_degrees[1:] == 2
    field_residuals[degree_two] += (
        meanfield * density * segment_modes[1:][degree_two] / 5.0
    )
    residual_vector = np.concatenate(
        [field_residuals, np.array([activity_residual])]
    )
    if np.any(~np.isfinite(residual_vector)):
        raise ValueError("full-sphere WLC phase residual is not finite")

    constant_segment_field = float(
        coefficients.aggregate_molecular_coefficient * aggregate_density
        + 2.0
        * coefficients.angular_excluded_scale
        * density
        * basis.onsager_eigenvalues[0]
    )
    physical_lambda = float(lambda_effective - constant_segment_field)
    ideal_stacking = float(
        aggregate_density
        * (
            np.log(population.amplitude)
            - 1.0
            + beta_value * stacking
        )
        - float(lambda_effective) * density
        - density * np.dot(field, segment_modes[1:])
    )
    independent_hard = float(
        coefficients.aggregate_molecular_coefficient
        * aggregate_density
        * density
        + coefficients.aggregate_aggregate_coefficient * aggregate_density**2
    )
    angular_hard = float(
        coefficients.angular_excluded_scale
        * density**2
        * np.dot(basis.onsager_eigenvalues, segment_modes**2)
    )
    hard = independent_hard + angular_hard
    second_rank_squared = float(
        np.dot(
            segment_modes[basis.mode_degrees == 2],
            segment_modes[basis.mode_degrees == 2],
        )
    )
    meanfield_free_energy = float(
        -0.1 * meanfield * density**2 * second_rank_squared
    )
    free_energy = float(
        ideal_stacking + hard + meanfield_free_energy
    )
    virial_pressure = float(
        aggregate_density + hard + meanfield_free_energy
    )
    legendre_pressure = float(-physical_lambda * density - free_energy)
    state = Chapter6SphericalWLCPhaseState(
        basis=basis,
        propagator=propagator,
        population=population,
        geometry=coefficients,
        beta=beta_value,
        stacking_energy=stacking,
        maier_saupe_strength=meanfield,
        target_molecular_density=density,
        field_coefficients=field.copy(),
        lambda_effective=float(lambda_effective),
        physical_lambda=physical_lambda,
        constant_segment_field=constant_segment_field,
        segment_harmonic_coefficients=segment_modes,
        second_rank_order_norm=float(np.sqrt(second_rank_squared / 5.0)),
        ideal_stacking_free_energy_density=ideal_stacking,
        orientation_independent_hard_free_energy_density=independent_hard,
        angular_hard_free_energy_density=angular_hard,
        hard_free_energy_density=hard,
        maier_saupe_free_energy_density=meanfield_free_energy,
        free_energy_density=free_energy,
        virial_osmotic_pressure=virial_pressure,
        legendre_osmotic_pressure=legendre_pressure,
        pressure_identity_error=float(legendre_pressure - virial_pressure),
    )
    return Chapter6SphericalWLCPhaseResidual(
        state=state,
        activity_residual=activity_residual,
        field_residuals=field_residuals,
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def evaluate_chapter6_spherical_wlc_isotropic_state(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCGeometry,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
) -> Chapter6SphericalWLCPhaseResidual:
    """Evaluate the analytic isotropic WLC state for any persistence length."""

    density, beta_value, stacking, meanfield = _validate_phase_controls(
        molecular_density,
        beta,
        stacking_energy,
        maier_saupe_strength,
    )
    coefficients = _validate_geometry(geometry)

    def residual(log_ratio: float) -> float:
        ratio = float(np.exp(log_ratio))
        aggregate_density = density * (1.0 - ratio)
        log_amplitude = (
            np.log(density)
            + 2.0 * np.log(-np.expm1(log_ratio))
            - log_ratio
        )
        return float(
            log_amplitude
            + beta_value * stacking
            + coefficients.aggregate_molecular_coefficient * density
            + 2.0
            * coefficients.aggregate_aggregate_coefficient
            * aggregate_density
        )

    lower = -80.0
    upper = -1e-14
    if residual(lower) <= 0.0 or residual(upper) >= 0.0:
        raise RuntimeError("could not bracket the isotropic WLC ratio")
    for _ in range(200):
        midpoint = 0.5 * (lower + upper)
        if residual(midpoint) > 0.0:
            lower = midpoint
        else:
            upper = midpoint
        if upper - lower < 2e-14:
            break
    log_ratio = 0.5 * (lower + upper)
    return evaluate_chapter6_spherical_wlc_phase_residual(
        basis=basis,
        molecular_density=density,
        field_coefficients=np.zeros(len(basis.mode_degrees) - 1),
        lambda_effective=-log_ratio,
        beta=beta_value,
        stacking_energy=stacking,
        geometry=coefficients,
        persistence_length=persistence_length,
        maier_saupe_strength=meanfield,
    )


def solve_chapter6_spherical_wlc_phase(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    initial_field_coefficients: np.ndarray,
    initial_lambda_effective: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCGeometry,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    tolerance: float = 1e-9,
    max_iterations: int = 60,
    finite_difference_step: float = 1e-5,
    require_ordered: bool = True,
) -> Chapter6SphericalWLCPhaseRoot:
    """Solve all harmonic fields and aggregate activity at fixed mass."""

    tolerance_value = float(tolerance)
    difference_step = float(finite_difference_step)
    if not np.isfinite(tolerance_value) or tolerance_value <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations,
        (int, np.integer),
    ):
        raise TypeError("max_iterations must be an integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not np.isfinite(difference_step) or difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    field = np.asarray(initial_field_coefficients, dtype=float)
    expected_fields = len(basis.mode_degrees) - 1
    if field.shape != (expected_fields,) or np.any(~np.isfinite(field)):
        raise ValueError(
            "initial_field_coefficients must contain every finite mode"
        )
    if not np.isfinite(initial_lambda_effective):
        raise ValueError("initial_lambda_effective must be finite")
    vector = np.concatenate([field, [float(initial_lambda_effective)]])

    def evaluate(candidate: np.ndarray) -> Chapter6SphericalWLCPhaseResidual:
        return evaluate_chapter6_spherical_wlc_phase_residual(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=candidate[:-1],
            lambda_effective=float(candidate[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            geometry=geometry,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )

    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(int(max_iterations)):
        if current.max_abs_residual < tolerance_value:
            break
        base = current.residual_vector
        jacobian = np.empty((base.size, vector.size), dtype=float)
        for index in range(vector.size):
            step = difference_step * max(1.0, abs(vector[index]))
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
        for _ in range(28):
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

    pressure_closed = abs(current.state.pressure_identity_error) <= max(
        1e-8,
        10.0 * tolerance_value,
    )
    residual_closed = current.max_abs_residual < tolerance_value
    tail_closed = current.state.population.tail_exponent < 0.0
    ordered = current.state.second_rank_order_norm > 1e-4
    stationary = bool(
        residual_closed
        and pressure_closed
        and tail_closed
        and (ordered or not require_ordered)
    )
    if stationary:
        status = "spherical_wlc_phase_stationary"
    elif residual_closed and require_ordered and not ordered:
        status = "spherical_wlc_ordered_branch_lost"
    elif residual_closed and not pressure_closed:
        status = "spherical_wlc_pressure_identity_not_closed"
    else:
        status = "spherical_wlc_phase_not_converged"
    return Chapter6SphericalWLCPhaseRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        stationary=stationary,
        status=status,
    )


def evaluate_chapter6_spherical_wlc_reduced_state(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    field_coefficients: np.ndarray,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCGeometry,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    activity_tolerance: float = 1e-11,
    max_iterations: int = 160,
) -> Chapter6SphericalWLCReducedState:
    """Eliminate `lambda_effective` from aggregate mass action at fixed field."""

    tolerance = float(activity_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("activity_tolerance must be finite and positive")
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations,
        (int, np.integer),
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

    def evaluate(multiplier: float) -> Chapter6SphericalWLCPhaseResidual:
        return evaluate_chapter6_spherical_wlc_phase_residual(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=field,
            lambda_effective=multiplier,
            beta=beta,
            stacking_energy=stacking_energy,
            geometry=geometry,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )

    gap = 1e-6
    lower_state = None
    for _ in range(12):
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

    upper = propagator.dominant_eigenvalue + max(1.0, 2.0 * gap)
    upper_state = evaluate(upper)
    expansion = 1.0
    for _ in range(80):
        if upper_state.activity_residual > 0.0:
            break
        expansion *= 2.0
        upper = propagator.dominant_eigenvalue + expansion
        upper_state = evaluate(upper)
    else:
        raise ValueError("could not bracket the aggregate activity root")
    initial_lower = float(lower)
    initial_upper = float(upper)
    current = lower_state
    iterations = 0
    for iterations in range(1, int(max_iterations) + 1):
        midpoint = 0.5 * (lower + upper)
        current = evaluate(midpoint)
        if abs(current.activity_residual) < tolerance:
            break
        if current.activity_residual > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    closed = abs(current.activity_residual) < tolerance
    return Chapter6SphericalWLCReducedState(
        result=current,
        lower_lambda=initial_lower,
        upper_lambda=initial_upper,
        iterations=iterations,
        activity_closed=closed,
        status=(
            "spherical_wlc_activity_eliminated"
            if closed
            else "spherical_wlc_activity_not_closed"
        ),
    )


def evaluate_chapter6_spherical_wlc_reduced_hessian(
    residual: Chapter6SphericalWLCPhaseResidual,
    perturbation_size: float = 2e-4,
) -> Chapter6SphericalWLCReducedHessian:
    """Evaluate the complete fixed-density Hessian after activity elimination."""

    if not isinstance(residual, Chapter6SphericalWLCPhaseResidual):
        raise TypeError("residual must be a Chapter6SphericalWLCPhaseResidual")
    perturbation = float(perturbation_size)
    if not np.isfinite(perturbation) or perturbation <= 0.0:
        raise ValueError("perturbation_size must be finite and positive")
    state = residual.state
    if residual.max_abs_residual > 1e-7:
        raise ValueError("source residual must be stationary")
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
        beta=state.beta,
        stacking_energy=state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        maier_saupe_strength=state.maier_saupe_strength,
    )
    for column in range(field_count):
        direction = np.zeros(field_count)
        direction[column] = 1.0
        plus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field + perturbation * direction,
            **arguments,
        )
        minus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field - perturbation * direction,
            **arguments,
        )
        if not plus.activity_closed or not minus.activity_closed:
            raise ValueError("perturbed aggregate activity did not close")
        segment_response[:, column] = (
            plus.result.state.segment_harmonic_coefficients[1:]
            - minus.result.state.segment_harmonic_coefficients[1:]
        ) / (2.0 * perturbation)
        residual_jacobian[:, column] = (
            plus.result.field_residuals - minus.result.field_residuals
        ) / (2.0 * perturbation)

    raw_hessian = -state.target_molecular_density * np.dot(
        segment_response.T,
        residual_jacobian,
    )
    symmetry_error = float(
        np.max(np.abs(raw_hessian - raw_hessian.T))
    )
    reduced_hessian = 0.5 * (raw_hessian + raw_hessian.T)
    eigenvalues = np.linalg.eigvalsh(reduced_hessian)
    symmetry_tolerance = float(
        max(
            1e-6,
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
        raise ValueError("reduced WLC Hessian diagnostics must be finite")
    if symmetry_error > symmetry_tolerance:
        raise ValueError("reduced WLC Hessian symmetry did not close")
    return Chapter6SphericalWLCReducedHessian(
        source=residual,
        perturbation_size=perturbation,
        segment_response=_readonly(segment_response),
        residual_jacobian=_readonly(residual_jacobian),
        raw_hessian=_readonly(raw_hessian),
        reduced_hessian=_readonly(reduced_hessian),
        eigenvalues=_readonly(eigenvalues),
        symmetry_error=symmetry_error,
        symmetry_tolerance=symmetry_tolerance,
        status="spherical_wlc_reduced_hessian_closed",
    )


def evaluate_chapter6_spherical_wlc_axisymmetric_stability(
    residual: Chapter6SphericalWLCPhaseResidual,
    perturbation_size: float = 2e-4,
    axisymmetry_tolerance: float = 1e-7,
    block_tolerance: float = 5e-7,
    goldstone_tolerance: float = 5e-6,
    curvature_tolerance: float = 2e-4,
) -> Chapter6SphericalWLCAxisymmetricStability:
    """Classify every signed-m curvature block of an ordered axial root."""

    if not isinstance(residual, Chapter6SphericalWLCPhaseResidual):
        raise TypeError("residual must be a Chapter6SphericalWLCPhaseResidual")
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
    field = np.asarray(state.field_coefficients, dtype=float)
    nonaxisymmetric_norm = float(np.linalg.norm(field[orders != 0]))
    if nonaxisymmetric_norm > axis_limit:
        raise ValueError("source field must be axisymmetric in the current frame")

    certificate = evaluate_chapter6_spherical_wlc_reduced_hessian(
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

    degrees = np.asarray(state.basis.mode_degrees[1:], dtype=int)
    goldstone_tangents = np.zeros((2, len(field)), dtype=float)
    for row, order in enumerate((-1, 1)):
        for degree in sorted(set(degrees[orders == order].tolist())):
            axial = np.flatnonzero((degrees == degree) & (orders == 0))
            rotated = np.flatnonzero((degrees == degree) & (orders == order))
            if len(axial) != 1 or len(rotated) != 1:
                raise ValueError("rotational Goldstone sectors are incomplete")
            goldstone_tangents[row, rotated[0]] = (
                math.sqrt(0.5 * degree * (degree + 1.0)) * field[axial[0]]
            )
        norm = float(np.linalg.norm(goldstone_tangents[row]))
        if norm <= 0.0:
            raise ValueError("rotational Goldstone tangent must be nonzero")
        goldstone_tangents[row] /= norm

    tangent_images = np.dot(goldstone_tangents, hessian)
    goldstone = np.einsum(
        "ai,ai->a",
        tangent_images,
        goldstone_tangents,
        optimize=True,
    )
    goldstone_residuals = np.linalg.norm(
        tangent_images - goldstone[:, None] * goldstone_tangents,
        axis=1,
    )
    _, full_eigenvectors = np.linalg.eigh(hessian)
    near_zero = full_eigenvectors[
        :,
        np.argsort(np.abs(certificate.eigenvalues))[:2],
    ]
    goldstone_subspace_overlap = float(
        np.min(
            np.linalg.svd(
                np.dot(goldstone_tangents, near_zero),
                compute_uv=False,
            )
        )
    )

    tangent_basis, _ = np.linalg.qr(goldstone_tangents.T, mode="complete")
    physical_basis = tangent_basis[:, 2:]
    if not physical_basis.shape[1]:
        raise ValueError("physical curvature sector is incomplete")
    physical_hessian = _orthogonal_similarity_transform(
        physical_basis,
        hessian,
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
        minimum_nongoldstone,
        nonaxisymmetric_norm,
        goldstone_subspace_overlap,
        *goldstone,
        *goldstone_residuals,
        *block_minima,
    )
    if any(not np.isfinite(value) for value in diagnostics):
        raise ValueError("axisymmetric stability diagnostics must be finite")
    locally_stable = bool(
        cross_block <= block_limit
        and paired_error <= block_limit
        and union_error <= block_limit
        and np.max(np.abs(goldstone)) <= goldstone_limit
        and np.max(goldstone_residuals) <= block_limit
        and goldstone_subspace_overlap >= 1.0 - block_limit
        and minimum_nongoldstone >= -curvature_limit
    )
    return Chapter6SphericalWLCAxisymmetricStability(
        reduced_hessian=certificate,
        signed_orders=signed_orders,
        block_indices=tuple(_readonly_integer(values) for values in indices),
        block_eigenvalues=tuple(_readonly(values) for values in block_spectra),
        block_minimum_curvatures=_readonly(block_minima),
        cross_block_max_abs=cross_block,
        paired_block_spectrum_error=paired_error,
        block_union_spectrum_error=union_error,
        goldstone_curvatures=_readonly(goldstone),
        goldstone_tangents=_readonly(goldstone_tangents),
        goldstone_residuals=_readonly(goldstone_residuals),
        goldstone_subspace_overlap=goldstone_subspace_overlap,
        minimum_nongoldstone_curvature=minimum_nongoldstone,
        nonaxisymmetric_field_norm=nonaxisymmetric_norm,
        axisymmetry_tolerance=axis_limit,
        block_tolerance=block_limit,
        goldstone_tolerance=goldstone_limit,
        curvature_tolerance=curvature_limit,
        locally_stable=locally_stable,
        status=(
            "spherical_wlc_axisymmetric_stability_closed"
            if locally_stable
            else "spherical_wlc_axisymmetric_stability_not_closed"
        ),
    )


def evaluate_chapter6_spherical_wlc_generalized_stability(
    stability: Chapter6SphericalWLCAxisymmetricStability,
    susceptibility_tolerance: float = 1e-10,
    reconstruction_tolerance: float = 2e-8,
    curvature_tolerance: float = 0.0,
) -> Chapter6SphericalWLCGeneralizedStability:
    """Measure physical curvature in the WLC susceptibility metric."""

    if not isinstance(stability, Chapter6SphericalWLCAxisymmetricStability):
        raise TypeError(
            "stability must be a Chapter6SphericalWLCAxisymmetricStability"
        )
    tolerances = tuple(
        float(value)
        for value in (
            susceptibility_tolerance,
            reconstruction_tolerance,
            curvature_tolerance,
        )
    )
    if any(not np.isfinite(value) for value in tolerances):
        raise ValueError("generalized stability tolerances must be finite")
    if tolerances[0] <= 0.0 or tolerances[1] <= 0.0 or tolerances[2] < 0.0:
        raise ValueError(
            "generalized stability tolerances must be positive or nonnegative"
        )
    susceptibility_limit, reconstruction_limit, curvature_limit = tolerances

    certificate = stability.reduced_hessian
    response = np.asarray(certificate.segment_response, dtype=float)
    hessian = np.asarray(certificate.reduced_hessian, dtype=float)
    tangents = np.asarray(stability.goldstone_tangents, dtype=float)
    if response.ndim != 2 or response.shape[0] != response.shape[1]:
        raise ValueError("segment response must be a square matrix")
    if hessian.shape != response.shape:
        raise ValueError("reduced Hessian and segment response must agree")
    if tangents.shape != (2, response.shape[0]):
        raise ValueError("exactly two full-dimensional rotation tangents required")
    arrays = (response, hessian, tangents)
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("generalized stability inputs must be finite")

    susceptibility_symmetry_error = float(
        np.max(np.abs(response - response.T))
    )
    susceptibility = -0.5 * (response + response.T)
    susceptibility_eigenvalues, susceptibility_eigenvectors = np.linalg.eigh(
        susceptibility
    )
    if float(np.min(susceptibility_eigenvalues)) <= susceptibility_limit:
        raise ValueError("WLC susceptibility metric must be positive definite")
    square_roots = np.sqrt(susceptibility_eigenvalues)
    inverse_square_roots = 1.0 / square_roots
    susceptibility_half = np.dot(
        susceptibility_eigenvectors
        * square_roots[None, :],
        susceptibility_eigenvectors.T,
    )
    susceptibility_inverse_half = np.dot(
        susceptibility_eigenvectors
        * inverse_square_roots[None, :],
        susceptibility_eigenvectors.T,
    )
    whitened = _orthogonal_similarity_transform(
        susceptibility_inverse_half,
        hessian,
    )
    whitened = 0.5 * (whitened + whitened.T)

    mapped_tangents = np.dot(susceptibility_half, tangents.T)
    tangent_singular_values = np.linalg.svd(
        mapped_tangents,
        compute_uv=False,
    )
    tangent_rank_tolerance = float(
        max(mapped_tangents.shape)
        * np.finfo(float).eps
        * np.max(tangent_singular_values)
    )
    if float(np.min(tangent_singular_values)) <= tangent_rank_tolerance:
        raise ValueError("rotation tangents must be linearly independent")
    tangent_basis = np.linalg.qr(mapped_tangents, mode="complete")[0]
    normalized_tangents = tangent_basis[:, :2]
    physical_basis = tangent_basis[:, 2:]
    if not physical_basis.shape[1]:
        raise ValueError("generalized physical curvature sector is incomplete")
    physical_hessian = _orthogonal_similarity_transform(
        physical_basis,
        whitened,
    )
    physical_hessian = 0.5 * (physical_hessian + physical_hessian.T)
    physical_eigenvalues = np.linalg.eigvalsh(physical_hessian)
    minimum_physical = float(np.min(physical_eigenvalues))

    tangent_images = np.dot(whitened, normalized_tangents)
    goldstone_curvatures = np.einsum(
        "ia,ia->a",
        normalized_tangents,
        tangent_images,
        optimize=True,
    )
    goldstone_residuals = np.linalg.norm(
        tangent_images - normalized_tangents * goldstone_curvatures[None, :],
        axis=0,
    )
    full_eigenvalues, full_eigenvectors = np.linalg.eigh(whitened)
    near_zero = full_eigenvectors[
        :,
        np.argsort(np.abs(full_eigenvalues))[:2],
    ]
    goldstone_overlap = float(
        np.min(
            np.linalg.svd(
                np.dot(normalized_tangents.T, near_zero),
                compute_uv=False,
            )
        )
    )

    susceptibility_reconstruction_error = float(
        np.max(
            np.abs(
                susceptibility - np.dot(susceptibility_half, susceptibility_half)
            )
        )
    )
    generalized_reconstruction_error = float(
        np.max(
            np.abs(
                hessian
                - np.dot(
                    np.dot(susceptibility_half, whitened),
                    susceptibility_half,
                )
            )
        )
    )
    condition_number = float(
        np.max(susceptibility_eigenvalues)
        / np.min(susceptibility_eigenvalues)
    )
    diagnostics = (
        susceptibility_symmetry_error,
        susceptibility_reconstruction_error,
        generalized_reconstruction_error,
        condition_number,
        minimum_physical,
        goldstone_overlap,
        *goldstone_curvatures,
        *goldstone_residuals,
        *physical_eigenvalues,
    )
    if any(not np.isfinite(value) for value in diagnostics):
        raise ValueError("generalized stability diagnostics must be finite")
    goldstone_limit = max(5e-5, 10.0 * stability.goldstone_tolerance)
    locally_stable = bool(
        stability.locally_stable
        and susceptibility_symmetry_error <= stability.block_tolerance
        and susceptibility_reconstruction_error <= reconstruction_limit
        and generalized_reconstruction_error <= reconstruction_limit
        and np.max(np.abs(goldstone_curvatures)) <= goldstone_limit
        and np.max(goldstone_residuals) <= goldstone_limit
        and goldstone_overlap >= 1.0 - stability.block_tolerance
        and minimum_physical >= -curvature_limit
    )
    return Chapter6SphericalWLCGeneralizedStability(
        source=stability,
        susceptibility_metric=_readonly(susceptibility),
        susceptibility_eigenvalues=_readonly(susceptibility_eigenvalues),
        susceptibility_condition_number=condition_number,
        susceptibility_symmetry_error=susceptibility_symmetry_error,
        susceptibility_reconstruction_error=(
            susceptibility_reconstruction_error
        ),
        whitened_hessian=_readonly(whitened),
        physical_generalized_eigenvalues=_readonly(physical_eigenvalues),
        generalized_goldstone_curvatures=_readonly(goldstone_curvatures),
        generalized_goldstone_residuals=_readonly(goldstone_residuals),
        generalized_goldstone_subspace_overlap=goldstone_overlap,
        generalized_reconstruction_error=generalized_reconstruction_error,
        minimum_physical_curvature=minimum_physical,
        susceptibility_tolerance=susceptibility_limit,
        reconstruction_tolerance=reconstruction_limit,
        curvature_tolerance=curvature_limit,
        locally_stable=locally_stable,
        status=(
            "spherical_wlc_generalized_stability_closed"
            if locally_stable
            else "spherical_wlc_generalized_stability_not_closed"
        ),
    )


def evaluate_chapter6_spherical_wlc_terminal_curvature(
    residual: Chapter6SphericalWLCPhaseResidual,
    perturbation_size: float = 2e-4,
) -> Chapter6SphericalWLCTerminalCurvature:
    """Evaluate the two one-dimensional signed terminal harmonic blocks."""

    if not isinstance(residual, Chapter6SphericalWLCPhaseResidual):
        raise TypeError("residual must be a Chapter6SphericalWLCPhaseResidual")
    perturbation = float(perturbation_size)
    if not np.isfinite(perturbation) or perturbation <= 0.0:
        raise ValueError("perturbation_size must be finite and positive")
    state = residual.state
    if residual.max_abs_residual > 1e-7:
        raise ValueError("source residual must be stationary")
    if abs(state.pressure_identity_error) > 1e-7:
        raise ValueError("source pressure identity must be closed")
    if state.population.tail_exponent >= 0.0:
        raise ValueError("source aggregate tail must be normalizable")
    if state.second_rank_order_norm <= 1e-3:
        raise ValueError("source must be an ordered axisymmetric root")

    degrees = np.asarray(state.basis.mode_degrees[1:], dtype=int)
    orders = np.asarray(state.basis.mode_orders[1:], dtype=int)
    field = np.asarray(state.field_coefficients, dtype=float)
    if len(field) != len(degrees) or orders.shape != degrees.shape:
        raise ValueError("source basis and field dimensions must agree")
    if float(np.linalg.norm(field[orders != 0])) > 1e-7:
        raise ValueError("source field must be axisymmetric in the current frame")
    maximum_degree = int(state.basis.maximum_degree)
    if maximum_degree <= 0 or maximum_degree % 2:
        raise ValueError("terminal WLC degree must be positive and even")
    signed_orders = (-maximum_degree, maximum_degree)
    selected_indices = []
    for order in signed_orders:
        selected = np.flatnonzero(
            (degrees == maximum_degree) & (orders == order)
        )
        if len(selected) != 1:
            raise ValueError("each signed terminal sector must be one-dimensional")
        selected_indices.append(int(selected[0]))
    field_indices = np.asarray(selected_indices, dtype=int)

    arguments = dict(
        basis=state.basis,
        molecular_density=state.target_molecular_density,
        beta=state.beta,
        stacking_energy=state.stacking_energy,
        geometry=state.geometry,
        persistence_length=state.propagator.persistence_length,
        maier_saupe_strength=state.maier_saupe_strength,
    )
    segment_responses = np.empty(2)
    residual_responses = np.empty(2)
    for position, index in enumerate(field_indices):
        direction = np.zeros(len(field))
        direction[index] = 1.0
        plus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field + perturbation * direction,
            **arguments,
        )
        minus = evaluate_chapter6_spherical_wlc_reduced_state(
            field_coefficients=field - perturbation * direction,
            **arguments,
        )
        if not plus.activity_closed or not minus.activity_closed:
            raise ValueError("perturbed aggregate activity did not close")
        segment_responses[position] = (
            plus.result.state.segment_harmonic_coefficients[index + 1]
            - minus.result.state.segment_harmonic_coefficients[index + 1]
        ) / (2.0 * perturbation)
        residual_responses[position] = (
            plus.result.field_residuals[index]
            - minus.result.field_residuals[index]
        ) / (2.0 * perturbation)

    molecular_density = float(state.target_molecular_density)
    raw_curvatures = (
        -molecular_density * segment_responses * residual_responses
    )
    if np.any(segment_responses == 0.0):
        raise ValueError("terminal segment response must be nonzero")
    normalized_curvatures = raw_curvatures / (-segment_responses)
    density_ratios = normalized_curvatures / molecular_density
    arrays = (
        segment_responses,
        residual_responses,
        raw_curvatures,
        normalized_curvatures,
        density_ratios,
    )
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("terminal curvature diagnostics must be finite")
    pair_errors = tuple(float(abs(values[0] - values[1])) for values in arrays)
    return Chapter6SphericalWLCTerminalCurvature(
        source=residual,
        perturbation_size=perturbation,
        maximum_degree=maximum_degree,
        signed_orders=signed_orders,
        field_indices=_readonly_integer(field_indices),
        segment_responses=_readonly(segment_responses),
        residual_responses=_readonly(residual_responses),
        raw_curvatures=_readonly(raw_curvatures),
        normalized_curvatures=_readonly(normalized_curvatures),
        density_ratios=_readonly(density_ratios),
        segment_pair_error=pair_errors[0],
        residual_pair_error=pair_errors[1],
        raw_pair_error=pair_errors[2],
        normalized_pair_error=pair_errors[3],
        density_ratio_pair_error=pair_errors[4],
        status="spherical_wlc_terminal_curvature_evaluated",
    )


def _project_spherical_wlc_seed(
    basis: Chapter6SphericalWLCBasis,
    values: np.ndarray,
    concentration: float,
) -> np.ndarray:
    shape = np.asarray(values, dtype=float)
    shape -= float(np.dot(basis.quadrature.weights, shape))
    maximum = float(np.max(np.abs(shape)))
    if maximum <= 0.0:
        raise ValueError("WLC seed field must be nonconstant")
    coefficients = np.einsum(
        "ax,x,x->a",
        basis.basis_values,
        shape / maximum,
        basis.quadrature.weights,
        optimize=True,
    )
    return -float(concentration) * coefficients[1:]


def _spherical_wlc_seed_fields(
    basis: Chapter6SphericalWLCBasis,
    concentration: float,
    continuation_field: np.ndarray | None,
) -> tuple[np.ndarray, ...]:
    directions = basis.quadrature.directions
    seeds = [np.zeros(len(basis.mode_degrees) - 1)]
    for axis in (
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 2.0, -1.0]),
        np.array([1.0, -1.0, 2.0]),
    ):
        unit = axis / np.linalg.norm(axis)
        seeds.append(
            _project_spherical_wlc_seed(
                basis,
                np.dot(directions, unit) ** 2,
                concentration,
            )
        )
    for tensor in (
        np.diag([1.0, -1.0, 0.0]),
        np.array(
            [[0.3, 0.4, -0.2], [0.4, -0.8, 0.1], [-0.2, 0.1, 0.5]]
        ),
    ):
        seeds.append(
            _project_spherical_wlc_seed(
                basis,
                np.einsum(
                    "ni,ij,nj->n",
                    directions,
                    tensor,
                    directions,
                ),
                concentration,
            )
        )
    if continuation_field is not None:
        continuation = np.asarray(continuation_field, dtype=float)
        if continuation.shape != (len(basis.mode_degrees) - 1,):
            raise ValueError("continuation_field has the wrong shape")
        seeds.append(continuation.copy())
    return tuple(seeds)


def _spherical_wlc_degree_norms(
    basis: Chapter6SphericalWLCBasis,
    modes: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            np.linalg.norm(modes[basis.mode_degrees == degree])
            for degree in range(2, basis.maximum_degree + 1, 2)
        ]
    )


def classify_chapter6_spherical_wlc_competing_roots(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCGeometry,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    seed_concentration: float = 6.0,
    continuation_field: np.ndarray | None = None,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 80,
    finite_difference_step: float = 1e-5,
    perturbation_size: float = 2e-4,
    curvature_tolerance: float = 2e-4,
) -> Chapter6SphericalWLCCompetition:
    """Solve symmetry-distinct roots and test reduced-free-energy curvatures."""

    concentration = float(seed_concentration)
    perturbation = float(perturbation_size)
    curvature_limit = float(curvature_tolerance)
    if not np.isfinite(concentration) or concentration <= 0.0:
        raise ValueError("seed_concentration must be finite and positive")
    if not np.isfinite(perturbation) or perturbation <= 0.0:
        raise ValueError("perturbation_size must be finite and positive")
    if not np.isfinite(curvature_limit) or curvature_limit < 0.0:
        raise ValueError("curvature_tolerance must be finite and nonnegative")
    seeds = _spherical_wlc_seed_fields(
        basis,
        concentration,
        continuation_field,
    )
    roots: list[Chapter6SphericalWLCPhaseRoot] = []
    for seed in seeds:
        reduced = evaluate_chapter6_spherical_wlc_reduced_state(
            basis=basis,
            molecular_density=molecular_density,
            field_coefficients=seed,
            beta=beta,
            stacking_energy=stacking_energy,
            geometry=geometry,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )
        roots.append(
            solve_chapter6_spherical_wlc_phase(
                basis=basis,
                molecular_density=molecular_density,
                initial_field_coefficients=seed,
                initial_lambda_effective=(
                    reduced.result.state.lambda_effective
                ),
                beta=beta,
                stacking_energy=stacking_energy,
                geometry=geometry,
                persistence_length=persistence_length,
                maier_saupe_strength=maier_saupe_strength,
                tolerance=phase_tolerance,
                max_iterations=phase_max_iterations,
                finite_difference_step=finite_difference_step,
                require_ordered=False,
            )
        )
    stationary_indices = tuple(
        index for index, root in enumerate(roots) if root.stationary
    )
    if not stationary_indices:
        raise ValueError("no stationary full-sphere WLC root was found")
    degree_norms = np.array(
        [
            _spherical_wlc_degree_norms(
                basis,
                root.result.state.segment_harmonic_coefficients,
            )
            for root in roots
        ]
    )
    distinct: list[int] = []
    for index in stationary_indices:
        state = roots[index].result.state
        if not any(
            abs(
                state.free_energy_density
                - roots[previous].result.state.free_energy_density
            )
            < 1e-7
            and abs(
                state.population.tail_exponent
                - roots[previous].result.state.population.tail_exponent
            )
            < 1e-6
            and np.max(np.abs(degree_norms[index] - degree_norms[previous]))
            < 1e-5
            for previous in distinct
        ):
            distinct.append(index)

    field_count = len(basis.mode_degrees) - 1
    reduced_hessians = np.full(
        (len(roots), field_count, field_count),
        np.nan,
    )
    hessian_eigenvalues = np.full((len(roots), field_count), np.nan)
    hessian_symmetry_errors = np.full(len(roots), np.nan)
    curvatures = np.full(len(roots), np.nan)
    for index in stationary_indices:
        certificate = evaluate_chapter6_spherical_wlc_reduced_hessian(
            roots[index].result,
            perturbation_size=perturbation,
        )
        reduced_hessians[index] = certificate.reduced_hessian
        hessian_eigenvalues[index] = certificate.eigenvalues
        hessian_symmetry_errors[index] = certificate.symmetry_error
        curvatures[index] = float(certificate.eigenvalues[0])

    preferred_index = min(
        stationary_indices,
        key=lambda index: roots[index].result.state.free_energy_density,
    )
    tested_local_minimum = bool(
        curvatures[preferred_index] >= -curvature_limit
    )
    return Chapter6SphericalWLCCompetition(
        roots=tuple(roots),
        stationary_indices=stationary_indices,
        distinct_stationary_indices=tuple(distinct),
        degree_norms=degree_norms,
        reduced_hessians=reduced_hessians,
        reduced_hessian_eigenvalues=hessian_eigenvalues,
        reduced_hessian_symmetry_errors=hessian_symmetry_errors,
        minimum_tested_curvatures=curvatures,
        curvature_tolerance=curvature_limit,
        preferred_index=preferred_index,
        preferred_root=roots[preferred_index],
        sampled_preferred=True,
        tested_local_minimum=tested_local_minimum,
        status=(
            "sampled_preferred_spherical_wlc_root"
            if len(distinct) >= 2
            else "insufficient_distinct_spherical_wlc_roots"
        ),
    )


def evaluate_chapter6_spherical_wlc_coexistence_point(
    nematic: Chapter6SphericalWLCPhaseRoot,
    competition: Chapter6SphericalWLCCompetition | None = None,
    isotropic_density_tolerance: float = 1e-12,
    order_threshold: float = 1e-3,
) -> Chapter6SphericalWLCCoexistenceResidual:
    """Pair one ordered state with its equal-physical-multiplier isotropic state."""

    density_tolerance = float(isotropic_density_tolerance)
    threshold = float(order_threshold)
    if not np.isfinite(density_tolerance) or density_tolerance <= 0.0:
        raise ValueError(
            "isotropic_density_tolerance must be finite and positive"
        )
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("order_threshold must be finite and positive")
    if not nematic.stationary:
        raise ValueError("nematic root must be stationary")
    state = nematic.result.state
    if state.second_rank_order_norm <= threshold:
        raise ValueError("nematic root must retain nonzero second-rank order")
    if state.population.tail_exponent >= 0.0:
        raise ValueError("nematic aggregate tail must be normalizable")
    if abs(state.pressure_identity_error) > 1e-7:
        raise ValueError("nematic pressure identity must be closed")

    sampled_preferred = False
    tested_local_minimum = False
    if competition is not None:
        matching = tuple(
            index
            for index, root in enumerate(competition.roots)
            if root.stationary
            and abs(
                root.result.state.target_molecular_density
                - state.target_molecular_density
            )
            <= 1e-12 * max(1.0, state.target_molecular_density)
            and abs(
                root.result.state.free_energy_density
                - state.free_energy_density
            )
            <= 1e-8
            and np.allclose(
                root.result.state.field_coefficients,
                state.field_coefficients,
                rtol=0.0,
                atol=1e-7,
            )
        )
        if not matching:
            raise ValueError("competition must classify the supplied nematic root")
        if competition.preferred_root.result.state.free_energy_density < (
            state.free_energy_density - 1e-8
        ):
            raise ValueError("a lower sampled stationary competitor exists")
        sampled_preferred = bool(
            abs(
                competition.preferred_root.result.state.free_energy_density
                - state.free_energy_density
            )
            <= 1e-8
        )
        tested_local_minimum = bool(
            np.all(
                competition.minimum_tested_curvatures[list(matching)]
                >= -competition.curvature_tolerance
            )
        )
        if sampled_preferred and not competition.tested_local_minimum:
            tested_local_minimum = False

    target = state.physical_lambda
    upper_density = state.target_molecular_density

    def evaluate_isotropic(density: float) -> Chapter6SphericalWLCPhaseResidual:
        return evaluate_chapter6_spherical_wlc_isotropic_state(
            basis=state.basis,
            molecular_density=density,
            beta=state.beta,
            stacking_energy=state.stacking_energy,
            geometry=state.geometry,
            persistence_length=state.propagator.persistence_length,
            maier_saupe_strength=state.maier_saupe_strength,
        )

    lower_density = max(1e-12, 1e-10 * upper_density)
    lower = evaluate_isotropic(lower_density)
    upper = evaluate_isotropic(upper_density)
    if not (
        lower.state.physical_lambda >= target
        and upper.state.physical_lambda <= target
    ):
        raise ValueError("isotropic physical multiplier was not bracketed")
    isotropic = lower
    for _ in range(160):
        midpoint_density = 0.5 * (lower_density + upper_density)
        isotropic = evaluate_isotropic(midpoint_density)
        if isotropic.state.physical_lambda > target:
            lower_density = midpoint_density
        else:
            upper_density = midpoint_density
        if (
            abs(isotropic.state.physical_lambda - target) < 1e-12
            and upper_density - lower_density
            <= density_tolerance * max(1.0, upper_density)
        ):
            break
    isotropic = evaluate_isotropic(0.5 * (lower_density + upper_density))
    multiplier = float(isotropic.state.physical_lambda - target)
    pressure = float(
        isotropic.state.virial_osmotic_pressure
        - state.virial_osmotic_pressure
    )
    residual = np.array([multiplier, pressure])
    tails = bool(
        isotropic.state.population.tail_exponent < 0.0
        and state.population.tail_exponent < 0.0
    )
    return Chapter6SphericalWLCCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        residual_vector=residual,
        max_abs_residual=float(np.max(np.abs(residual))),
        nematic_order_parameter=state.second_rank_order_norm,
        tails_normalizable=tails,
        sampled_preferred=sampled_preferred,
        tested_local_minimum=tested_local_minimum,
    )


def _adjacent_spherical_wlc_pressure_sign_changes(
    valid: np.ndarray,
    pressure_residuals: np.ndarray,
) -> tuple[tuple[int, int], ...]:
    """Return sign changes only across adjacent valid original samples."""

    validity = np.asarray(valid, dtype=bool)
    residuals = np.asarray(pressure_residuals, dtype=float)
    if validity.ndim != 1 or residuals.shape != validity.shape:
        raise ValueError("valid and pressure_residuals must be matching vectors")
    if np.any(~np.isfinite(residuals[validity])):
        raise ValueError("valid pressure residuals must be finite")
    return tuple(
        (index, index + 1)
        for index in range(len(validity) - 1)
        if validity[index]
        and validity[index + 1]
        and residuals[index] * residuals[index + 1] <= 0.0
    )


def scan_chapter6_spherical_wlc_coexistence_bracket(
    basis: Chapter6SphericalWLCBasis,
    nematic_molecular_densities: np.ndarray,
    beta: float,
    stacking_energy: float,
    geometry: Chapter6SphericalWLCGeometry,
    persistence_length: float,
    maier_saupe_strength: float = 0.0,
    seed_concentration: float = 6.0,
    phase_tolerance: float = 1e-8,
    phase_max_iterations: int = 100,
    finite_difference_step: float = 1e-5,
    perturbation_size: float = 2e-4,
    curvature_tolerance: float = 2e-4,
    isotropic_density_tolerance: float = 1e-12,
    order_threshold: float = 1e-3,
    branch_signature_tolerance: float = 0.35,
) -> Chapter6SphericalWLCBracketScan:
    """Scan decreasing ordered densities for an adjacent pressure bracket."""

    densities = np.asarray(nematic_molecular_densities, dtype=float)
    if (
        densities.ndim != 1
        or len(densities) < 2
        or np.any(~np.isfinite(densities))
        or np.any(densities <= 0.0)
        or np.any(np.diff(densities) >= 0.0)
    ):
        raise ValueError(
            "nematic_molecular_densities must be strictly decreasing"
        )
    signature_tolerance = float(branch_signature_tolerance)
    if not np.isfinite(signature_tolerance) or signature_tolerance <= 0.0:
        raise ValueError("branch_signature_tolerance must be finite and positive")
    points: list[Chapter6SphericalWLCBranchPoint] = []
    continuation: np.ndarray | None = None
    continuation_signature: np.ndarray | None = None
    for density in densities:
        try:
            competition = classify_chapter6_spherical_wlc_competing_roots(
                basis=basis,
                molecular_density=float(density),
                beta=beta,
                stacking_energy=stacking_energy,
                geometry=geometry,
                persistence_length=persistence_length,
                maier_saupe_strength=maier_saupe_strength,
                seed_concentration=seed_concentration,
                continuation_field=continuation,
                phase_tolerance=phase_tolerance,
                phase_max_iterations=phase_max_iterations,
                finite_difference_step=finite_difference_step,
                perturbation_size=perturbation_size,
                curvature_tolerance=curvature_tolerance,
            )
        except ValueError:
            points.append(
                Chapter6SphericalWLCBranchPoint(
                    requested_nematic_molecular_density=float(density),
                    competition=None,
                    nematic=None,
                    isotropic=None,
                    residual=None,
                    valid=False,
                    status="stationary_root_competition_failed",
                )
            )
            continue
        nematic_index = (
            competition.preferred_index
            if continuation is None
            else len(competition.roots) - 1
        )
        nematic = competition.roots[nematic_index]
        state = nematic.result.state
        signature = _spherical_wlc_degree_norms(
            basis,
            state.segment_harmonic_coefficients,
        )
        signature_step = 0.0
        if continuation_signature is not None:
            signature_step = float(
                np.linalg.norm(signature - continuation_signature)
                / max(1.0, np.linalg.norm(continuation_signature))
            )
        sampled_preferred = bool(
            abs(
                state.free_energy_density
                - competition.preferred_root.result.state.free_energy_density
            )
            <= 1e-8
        )
        candidate_stable = bool(
            competition.minimum_tested_curvatures[nematic_index]
            >= -competition.curvature_tolerance
        )
        if (
            not nematic.stationary
            or state.second_rank_order_norm <= order_threshold
            or not candidate_stable
            or not sampled_preferred
            or signature_step > signature_tolerance
        ):
            points.append(
                Chapter6SphericalWLCBranchPoint(
                    requested_nematic_molecular_density=float(density),
                    competition=competition,
                    nematic=nematic,
                    isotropic=None,
                    residual=None,
                    valid=False,
                    status="continued_ordered_root_failed_branch_gates",
                    branch_signature=signature,
                    branch_signature_step=signature_step,
                )
            )
            continue
        continuation = state.field_coefficients.copy()
        continuation_signature = signature.copy()
        try:
            residual = evaluate_chapter6_spherical_wlc_coexistence_point(
                nematic=nematic,
                competition=competition,
                isotropic_density_tolerance=isotropic_density_tolerance,
                order_threshold=order_threshold,
            )
        except ValueError:
            points.append(
                Chapter6SphericalWLCBranchPoint(
                    requested_nematic_molecular_density=float(density),
                    competition=competition,
                    nematic=nematic,
                    isotropic=None,
                    residual=None,
                    valid=False,
                    status="isotropic_equal_multiplier_branch_not_bracketed",
                )
            )
            continue
        valid = bool(
            residual.tails_normalizable
            and residual.sampled_preferred
            and residual.tested_local_minimum
            and residual.isotropic.state.target_molecular_density
            < state.target_molecular_density
        )
        points.append(
            Chapter6SphericalWLCBranchPoint(
                requested_nematic_molecular_density=float(density),
                competition=competition,
                nematic=nematic,
                isotropic=residual.isotropic,
                residual=residual,
                valid=valid,
                status=(
                    "equal_multiplier_ordered_branch_point"
                    if valid
                    else "equal_multiplier_branch_point_failed_gates"
                ),
                branch_signature=signature,
                branch_signature_step=signature_step,
            )
        )

    valid_mask = np.array([point.valid for point in points], dtype=bool)
    pressure_residuals = np.array(
        [
            point.residual.pressure_residual
            if point.residual is not None
            else np.nan
            for point in points
        ]
    )
    changes = _adjacent_spherical_wlc_pressure_sign_changes(
        valid_mask,
        pressure_residuals,
    )
    valid_points = tuple(point for point in points if point.valid)
    if changes:
        status = "pressure_bracket_found_between_adjacent_stationary_samples"
    elif len(valid_points) < 2:
        status = "insufficient_valid_stationary_samples"
    elif len(valid_points) < len(points):
        status = "stationary_sample_sequence_interrupted"
    else:
        status = "pressure_bracket_not_found_on_stationary_samples"
    return Chapter6SphericalWLCBracketScan(
        points=tuple(points),
        valid_points=valid_points,
        pressure_sign_change_indices=changes,
        pressure_bracket_found=bool(changes),
        status=status,
    )


def solve_chapter6_spherical_wlc_coexistence(
    scan: Chapter6SphericalWLCBracketScan,
    coexistence_tolerance: float = 2e-8,
    phase_tolerance: float = 1e-9,
    phase_max_iterations: int = 100,
    coexistence_max_iterations: int = 80,
    finite_difference_step: float = 1e-5,
    order_threshold: float = 1e-3,
    branch_signature_tolerance: float = 0.35,
) -> Chapter6SphericalWLCCoexistenceRoot:
    """Bisect the first validated adjacent isotropic-to-nematic pressure bracket."""

    tolerance = float(coexistence_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("coexistence_tolerance must be finite and positive")
    if isinstance(coexistence_max_iterations, (bool, np.bool_)) or not isinstance(
        coexistence_max_iterations,
        (int, np.integer),
    ):
        raise TypeError("coexistence_max_iterations must be an integer")
    if coexistence_max_iterations < 1:
        raise ValueError("coexistence_max_iterations must be positive")
    signature_tolerance = float(branch_signature_tolerance)
    if not np.isfinite(signature_tolerance) or signature_tolerance <= 0.0:
        raise ValueError("branch_signature_tolerance must be finite and positive")
    if not scan.pressure_bracket_found or not scan.pressure_sign_change_indices:
        raise ValueError("scan must contain an adjacent pressure bracket")
    left_index, right_index = scan.pressure_sign_change_indices[0]
    left_point = scan.points[left_index]
    right_point = scan.points[right_index]
    if (
        not left_point.valid
        or not right_point.valid
        or left_point.residual is None
        or right_point.residual is None
    ):
        raise ValueError("pressure bracket endpoints must both be valid")
    ordered = sorted(
        (left_point, right_point),
        key=lambda point: point.requested_nematic_molecular_density,
    )
    lower, upper = ordered
    if not (
        lower.residual is not None
        and upper.residual is not None
        and lower.residual.pressure_residual >= 0.0
        and upper.residual.pressure_residual <= 0.0
    ):
        raise ValueError(
            "pressure bracket must have the isotropic-to-nematic sign direction"
        )
    reference = upper.nematic.result.state
    phase_arguments = dict(
        basis=reference.basis,
        beta=reference.beta,
        stacking_energy=reference.stacking_energy,
        geometry=reference.geometry,
        persistence_length=reference.propagator.persistence_length,
        maier_saupe_strength=reference.maier_saupe_strength,
    )

    def evaluate(
        density: float,
        seed_point: Chapter6SphericalWLCBranchPoint,
    ) -> tuple[
        Chapter6SphericalWLCCoexistenceResidual,
        np.ndarray,
        float,
    ]:
        if seed_point.nematic is None or seed_point.branch_signature is None:
            raise ValueError("coexistence continuation seed is missing")
        seed = seed_point.nematic.result.state
        root = solve_chapter6_spherical_wlc_phase(
            **phase_arguments,
            molecular_density=density,
            initial_field_coefficients=seed.field_coefficients,
            initial_lambda_effective=seed.lambda_effective,
            tolerance=phase_tolerance,
            max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            require_ordered=True,
        )
        if not root.stationary:
            raise RuntimeError("ordered WLC branch was lost inside the bracket")
        signature = _spherical_wlc_degree_norms(
            reference.basis,
            root.result.state.segment_harmonic_coefficients,
        )
        signature_step = float(
            np.linalg.norm(signature - seed_point.branch_signature)
            / max(1.0, np.linalg.norm(seed_point.branch_signature))
        )
        if signature_step > signature_tolerance:
            raise RuntimeError("ordered WLC branch signature changed discontinuously")
        point = evaluate_chapter6_spherical_wlc_coexistence_point(
            nematic=root,
            order_threshold=order_threshold,
        )
        if (
            point.isotropic.state.target_molecular_density
            >= point.nematic.result.state.target_molecular_density
            or not point.tails_normalizable
        ):
            raise RuntimeError("coexistence branch invariants were lost")
        return point, signature, signature_step

    best = min(
        (lower.residual, upper.residual),
        key=lambda residual: abs(residual.pressure_residual),
    )
    pressure_history = [
        lower.residual.pressure_residual,
        upper.residual.pressure_residual,
    ]
    bracket_history: list[tuple[float, float]] = []
    signature_step_history: list[float] = []
    iterations = 0
    for iterations in range(1, int(coexistence_max_iterations) + 1):
        lower_density = lower.requested_nematic_molecular_density
        upper_density = upper.requested_nematic_molecular_density
        bracket_history.append((lower_density, upper_density))
        midpoint_density = 0.5 * (lower_density + upper_density)
        seed_point = (
            lower
            if midpoint_density - lower_density <= upper_density - midpoint_density
            else upper
        )
        midpoint, midpoint_signature, signature_step = evaluate(
            midpoint_density,
            seed_point,
        )
        signature_step_history.append(signature_step)
        pressure_history.append(midpoint.pressure_residual)
        if abs(midpoint.pressure_residual) < abs(best.pressure_residual):
            best = midpoint
        midpoint_point = Chapter6SphericalWLCBranchPoint(
            requested_nematic_molecular_density=midpoint_density,
            competition=None,
            nematic=midpoint.nematic,
            isotropic=midpoint.isotropic,
            residual=midpoint,
            valid=True,
            status="pressure_bisection_branch_point",
            branch_signature=midpoint_signature,
            branch_signature_step=signature_step,
        )
        if midpoint.pressure_residual >= 0.0:
            lower = midpoint_point
        else:
            upper = midpoint_point
        if abs(best.pressure_residual) < tolerance:
            break

    best_state = best.nematic.result.state
    competition = classify_chapter6_spherical_wlc_competing_roots(
        **phase_arguments,
        molecular_density=best_state.target_molecular_density,
        seed_concentration=6.0,
        continuation_field=best_state.field_coefficients,
        phase_tolerance=phase_tolerance,
        phase_max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
    )
    continuation_index = len(competition.roots) - 1
    continued_root = competition.roots[continuation_index]
    continued_signature = _spherical_wlc_degree_norms(
        reference.basis,
        continued_root.result.state.segment_harmonic_coefficients,
    )
    final_signature_step = float(
        np.linalg.norm(
            continued_signature
            - _spherical_wlc_degree_norms(
                reference.basis,
                best_state.segment_harmonic_coefficients,
            )
        )
        / max(
            1.0,
            np.linalg.norm(
                _spherical_wlc_degree_norms(
                    reference.basis,
                    best_state.segment_harmonic_coefficients,
                )
            ),
        )
    )
    signature_step_history.append(final_signature_step)
    continued_preferred = bool(
        abs(
            continued_root.result.state.free_energy_density
            - competition.preferred_root.result.state.free_energy_density
        )
        <= 1e-8
        and competition.minimum_tested_curvatures[continuation_index]
        >= -competition.curvature_tolerance
        and final_signature_step <= signature_tolerance
    )
    result = evaluate_chapter6_spherical_wlc_coexistence_point(
        nematic=continued_root,
        competition=competition,
        order_threshold=order_threshold,
    )
    converged = bool(
        abs(result.multiplier_residual) < tolerance
        and abs(result.pressure_residual) < tolerance
        and result.isotropic.state.target_molecular_density
        < result.nematic.result.state.target_molecular_density
        and result.nematic_order_parameter > order_threshold
        and result.tails_normalizable
        and result.sampled_preferred
        and result.tested_local_minimum
        and continued_preferred
    )
    return Chapter6SphericalWLCCoexistenceRoot(
        result=result,
        pressure_residual_history=tuple(pressure_history),
        nematic_density_bracket_history=tuple(bracket_history),
        branch_signature_step_history=tuple(signature_step_history),
        max_branch_signature_step=float(
            max(signature_step_history, default=0.0)
        ),
        iterations=iterations,
        converged=converged,
        status=(
            "spherical_wlc_coexistence_converged"
            if converged
            else "spherical_wlc_coexistence_not_converged"
        ),
    )


def evaluate_chapter6_spherical_wlc_length_fractionation(
    coexistence: Chapter6SphericalWLCCoexistenceRoot,
    lengths: np.ndarray,
) -> Chapter6SphericalWLCLengthFractionation:
    """Reconstruct phase-resolved integer-length populations at coexistence."""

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
    integer_lengths = requested.astype(int, copy=True)

    def reconstruct(
        state: Chapter6SphericalWLCPhaseState,
    ) -> tuple[np.ndarray, np.ndarray]:
        propagator = evaluate_chapter6_spherical_wlc_propagator(
            basis=state.basis,
            lengths=integer_lengths.astype(float),
            field_coefficients=state.field_coefficients,
            persistence_length=state.propagator.persistence_length,
        )
        log_densities = (
            np.log(state.population.amplitude)
            + propagator.log_partition_factors
            - state.lambda_effective * integer_lengths
        )
        number_densities = np.exp(log_densities)
        if np.any(~np.isfinite(number_densities)):
            raise ValueError("requested length densities are not representable")
        return number_densities, log_densities

    isotropic = coexistence.result.isotropic.state
    nematic = coexistence.result.nematic.result.state
    isotropic_densities, isotropic_logs = reconstruct(isotropic)
    nematic_densities, nematic_logs = reconstruct(nematic)
    enrichment = np.exp(nematic_logs - isotropic_logs)
    if np.any(~np.isfinite(enrichment)):
        raise ValueError("length enrichment ratios are not representable")
    enriched = np.flatnonzero(enrichment > 1.0)

    def reconstruction_errors(
        state: Chapter6SphericalWLCPhaseState,
        number_densities: np.ndarray,
    ) -> tuple[float, float]:
        aggregate = float(np.sum(number_densities))
        molecular = float(np.dot(integer_lengths, number_densities))
        return (
            abs(aggregate - state.population.aggregate_density)
            / state.population.aggregate_density,
            abs(molecular - state.population.molecular_density)
            / state.population.molecular_density,
        )

    isotropic_aggregate_error, isotropic_molecular_error = (
        reconstruction_errors(isotropic, isotropic_densities)
    )
    nematic_aggregate_error, nematic_molecular_error = reconstruction_errors(
        nematic,
        nematic_densities,
    )
    return Chapter6SphericalWLCLengthFractionation(
        lengths=integer_lengths,
        isotropic_number_densities=isotropic_densities,
        nematic_number_densities=nematic_densities,
        isotropic_aggregate_fractions=(
            isotropic_densities / isotropic.population.aggregate_density
        ),
        nematic_aggregate_fractions=(
            nematic_densities / nematic.population.aggregate_density
        ),
        isotropic_molecular_fractions=(
            integer_lengths
            * isotropic_densities
            / isotropic.population.molecular_density
        ),
        nematic_molecular_fractions=(
            integer_lengths
            * nematic_densities
            / nematic.population.molecular_density
        ),
        enrichment_ratios=enrichment,
        first_enriched_length=(
            int(integer_lengths[enriched[0]]) if len(enriched) else None
        ),
        mean_length_ratio=float(
            nematic.population.mean_length / isotropic.population.mean_length
        ),
        tail_enrichment_exponent=float(
            nematic.population.tail_exponent
            - isotropic.population.tail_exponent
        ),
        isotropic_aggregate_reconstruction_error=isotropic_aggregate_error,
        nematic_aggregate_reconstruction_error=nematic_aggregate_error,
        isotropic_molecular_reconstruction_error=isotropic_molecular_error,
        nematic_molecular_reconstruction_error=nematic_molecular_error,
    )


def evaluate_chapter6_spherical_wlc_lever_rule(
    coexistence: Chapter6SphericalWLCCoexistenceRoot,
    parent_molecular_density: float,
) -> Chapter6SphericalWLCLeverRule:
    """Return phase volume fractions for a parent inside the WLC binodal."""

    if not coexistence.converged:
        raise ValueError("coexistence root must be converged")
    parent = float(parent_molecular_density)
    if not np.isfinite(parent):
        raise ValueError("parent_molecular_density must be finite")
    isotropic = coexistence.result.isotropic.state.target_molecular_density
    nematic = (
        coexistence.result.nematic.result.state.target_molecular_density
    )
    if not isotropic <= parent <= nematic:
        raise ValueError(
            "parent_molecular_density must lie inside the coexistence interval"
        )
    nematic_fraction = float((parent - isotropic) / (nematic - isotropic))
    isotropic_fraction = float(1.0 - nematic_fraction)
    reconstructed = float(
        isotropic_fraction * isotropic + nematic_fraction * nematic
    )
    return Chapter6SphericalWLCLeverRule(
        parent_molecular_density=parent,
        isotropic_molecular_density=isotropic,
        nematic_molecular_density=nematic,
        isotropic_volume_fraction=isotropic_fraction,
        nematic_volume_fraction=nematic_fraction,
        reconstructed_parent_molecular_density=reconstructed,
        reconstruction_error=abs(reconstructed - parent),
    )

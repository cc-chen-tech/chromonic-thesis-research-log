"""Real-spherical-harmonic annealed WLC closure on the full sphere."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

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
    shifted = np.exp(contour_length * (eigenvalues - dominant))
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(eigenvalues[:, None]),
            np.abs(eigenvalues[None, :]),
        ),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    result = np.empty_like(gaps)
    numerator = shifted[:, None] - shifted[None, :]
    np.divide(numerator, gaps, out=result, where=~near)
    midpoint = 0.5 * (
        eigenvalues[:, None] + eigenvalues[None, :]
    )
    result[near] = contour_length * np.exp(
        contour_length * (midpoint[near] - dominant)
    )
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
    projections = eigenvectors.T @ initial
    dominant = float(eigenvalues[-1])
    transformed_perturbations = np.array(
        [
            eigenvectors.T @ (-tensor) @ eigenvectors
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
                projections @ ((divided * perturbation) @ projections)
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
    divided = _spectral_geometric_divided_difference(exponents)
    molecular_modes = np.empty(
        len(propagator.basis.mode_degrees),
        dtype=float,
    )
    for mode, tensor in enumerate(propagator.basis.gaunt_tensors):
        transformed = (
            propagator.eigenvectors.T @ tensor @ propagator.eigenvectors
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
    aggregate_density = float(amplitude * raw_aggregate)
    second_moment = float(amplitude * raw_second)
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

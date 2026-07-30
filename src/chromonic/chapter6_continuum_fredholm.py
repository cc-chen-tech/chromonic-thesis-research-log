"""Fredholm reduction of the Chapter 6 response-normalized WLC Hessian."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter5_wlc import _orthogonal_similarity_transform
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeneralizedStability,
)


@dataclass(frozen=True)
class Chapter6FredholmFactorization:
    """Finite Galerkin identity for the continuum compact correction."""

    source: Chapter6SphericalWLCGeneralizedStability
    molecular_density: float
    susceptibility_half: np.ndarray
    interaction_operator: np.ndarray
    compact_correction: np.ndarray
    correction_eigenvalues: np.ndarray
    predicted_whitened_hessian: np.ndarray
    maximum_reconstruction_error: float
    operator_reconstruction_error: float
    compact_symmetry_error: float
    goldstone_correction_residuals: np.ndarray
    minimum_physical_curvature: float
    finite_physical_ratio: float
    factorization_tolerance: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6ContinuumCoercivityCertificate:
    """Min-max lower bound from independently certified continuum errors."""

    source: Chapter6FredholmFactorization
    normalized_tail_bound: float
    normalized_quotient_bound: float
    total_normalized_error_bound: float
    finite_augmented_ratio: float
    continuum_lower_ratio: float
    continuum_lower_curvature: float
    coercive: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def evaluate_chapter6_fredholm_factorization(
    stability: Chapter6SphericalWLCGeneralizedStability,
    factorization_tolerance: float = 2e-6,
) -> Chapter6FredholmFactorization:
    """Reconstruct the generalized Hessian as M times identity plus compact."""

    if not isinstance(stability, Chapter6SphericalWLCGeneralizedStability):
        raise TypeError(
            "stability must be a Chapter6SphericalWLCGeneralizedStability"
        )
    if isinstance(factorization_tolerance, (bool, np.bool_)):
        raise TypeError("factorization_tolerance must be a real scalar")
    tolerance = float(factorization_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("factorization_tolerance must be finite and positive")

    axisymmetric = stability.source
    phase = axisymmetric.reduced_hessian.source
    state = phase.state
    density = float(state.target_molecular_density)
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("molecular density must be finite and positive")

    susceptibility = np.asarray(stability.susceptibility_metric, dtype=float)
    observed = np.asarray(stability.whitened_hessian, dtype=float)
    tangents = np.asarray(axisymmetric.goldstone_tangents, dtype=float)
    if susceptibility.ndim != 2 or susceptibility.shape[0] != susceptibility.shape[1]:
        raise ValueError("Fredholm matrix dimensions must be square")
    dimension = susceptibility.shape[0]
    if observed.shape != (dimension, dimension):
        raise ValueError("Fredholm matrix dimensions must agree")
    if tangents.shape != (2, dimension):
        raise ValueError("Fredholm tangent dimensions must agree")

    basis = state.basis
    degrees = np.asarray(basis.mode_degrees[1:], dtype=int)
    eigenvalues = np.asarray(basis.onsager_eigenvalues[1:], dtype=float)
    if degrees.shape != (dimension,) or eigenvalues.shape != (dimension,):
        raise ValueError("Fredholm basis dimensions must agree")
    arrays = (susceptibility, observed, tangents, eigenvalues)
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("Fredholm factorization inputs must be finite")

    susceptibility_eigenvalues, susceptibility_eigenvectors = np.linalg.eigh(
        0.5 * (susceptibility + susceptibility.T)
    )
    if float(np.min(susceptibility_eigenvalues)) <= 0.0:
        raise ValueError("Fredholm susceptibility must be positive definite")
    susceptibility_half = np.dot(
        susceptibility_eigenvectors
        * np.sqrt(susceptibility_eigenvalues)[None, :],
        susceptibility_eigenvectors.T,
    )

    excluded_scale = float(state.geometry.angular_excluded_scale)
    meanfield = float(state.maier_saupe_strength)
    if not math.isfinite(excluded_scale) or not math.isfinite(meanfield):
        raise ValueError("Fredholm interaction controls must be finite")
    interaction_diagonal = 2.0 * excluded_scale * density * eigenvalues
    interaction_diagonal[degrees == 2] -= meanfield * density / 5.0
    interaction = np.diag(interaction_diagonal)
    correction = _orthogonal_similarity_transform(
        susceptibility_half,
        interaction,
    )
    symmetry_error = float(np.max(np.abs(correction - correction.T)))
    correction = 0.5 * (correction + correction.T)
    predicted = density * (np.eye(dimension) + correction)
    difference = predicted - observed
    maximum_error = float(np.max(np.abs(difference)))
    operator_error = float(np.linalg.norm(difference, ord=2))
    correction_eigenvalues = np.linalg.eigvalsh(correction)

    mapped_tangents = np.dot(susceptibility_half, tangents.T)
    tangent_singular_values = np.linalg.svd(mapped_tangents, compute_uv=False)
    rank_tolerance = float(
        max(mapped_tangents.shape)
        * np.finfo(float).eps
        * max(1.0, float(np.max(tangent_singular_values)))
    )
    if float(np.min(tangent_singular_values)) <= rank_tolerance:
        raise ValueError("Fredholm rotation tangents must be independent")
    rotation_basis = np.linalg.qr(mapped_tangents, mode="reduced")[0]
    goldstone_residuals = np.linalg.norm(
        np.dot(correction, rotation_basis) + rotation_basis,
        axis=0,
    )

    diagnostics = (
        maximum_error,
        operator_error,
        symmetry_error,
        float(np.max(goldstone_residuals)),
        float(stability.minimum_physical_curvature),
    )
    if any(not math.isfinite(value) for value in diagnostics):
        raise ValueError("Fredholm diagnostics must be finite")
    finite_ratio = float(stability.minimum_physical_curvature / density)
    closed = bool(
        stability.locally_stable
        and maximum_error <= tolerance
        and operator_error <= tolerance
        and symmetry_error <= tolerance
        and np.max(goldstone_residuals) <= 10.0 * tolerance
        and stability.minimum_physical_curvature > 0.0
    )
    return Chapter6FredholmFactorization(
        source=stability,
        molecular_density=density,
        susceptibility_half=_readonly(susceptibility_half),
        interaction_operator=_readonly(interaction),
        compact_correction=_readonly(correction),
        correction_eigenvalues=_readonly(correction_eigenvalues),
        predicted_whitened_hessian=_readonly(predicted),
        maximum_reconstruction_error=maximum_error,
        operator_reconstruction_error=operator_error,
        compact_symmetry_error=symmetry_error,
        goldstone_correction_residuals=_readonly(goldstone_residuals),
        minimum_physical_curvature=float(
            stability.minimum_physical_curvature
        ),
        finite_physical_ratio=finite_ratio,
        factorization_tolerance=tolerance,
        closed=closed,
        status=(
            "chapter6_fredholm_factorization_closed"
            if closed
            else "chapter6_fredholm_factorization_not_closed"
        ),
    )


def evaluate_chapter6_continuum_coercivity_certificate(
    factorization: Chapter6FredholmFactorization,
    normalized_tail_bound: float,
    normalized_quotient_bound: float = 0.0,
) -> Chapter6ContinuumCoercivityCertificate:
    """Apply the finite-plus-tail min-max lower bound without estimating it."""

    if not isinstance(factorization, Chapter6FredholmFactorization):
        raise TypeError(
            "factorization must be a Chapter6FredholmFactorization"
        )
    if not factorization.closed:
        raise ValueError("factorization must be closed")
    bounds = (normalized_tail_bound, normalized_quotient_bound)
    if any(isinstance(value, (bool, np.bool_)) for value in bounds):
        raise TypeError("continuum error bounds must be real scalars")
    tail, quotient = (float(value) for value in bounds)
    if any(not math.isfinite(value) or value < 0.0 for value in (tail, quotient)):
        raise ValueError("continuum error bounds must be finite and nonnegative")

    finite_ratio = float(factorization.finite_physical_ratio)
    density = float(factorization.molecular_density)
    if not math.isfinite(finite_ratio) or finite_ratio <= 0.0:
        raise ValueError("finite physical ratio must be finite and positive")
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("factorization density must be finite and positive")
    finite_augmented = min(1.0, finite_ratio)
    total_error = tail + quotient
    lower_ratio = finite_augmented - total_error
    lower_curvature = density * lower_ratio
    coercive = bool(lower_ratio > 0.0)
    return Chapter6ContinuumCoercivityCertificate(
        source=factorization,
        normalized_tail_bound=tail,
        normalized_quotient_bound=quotient,
        total_normalized_error_bound=total_error,
        finite_augmented_ratio=finite_augmented,
        continuum_lower_ratio=lower_ratio,
        continuum_lower_curvature=lower_curvature,
        coercive=coercive,
        status=(
            "chapter6_continuum_coercivity_certified"
            if coercive
            else "chapter6_continuum_coercivity_not_certified"
        ),
    )

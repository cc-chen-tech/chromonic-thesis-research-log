"""Exact-infinite annealed rigid-spherocylinder theory on the full sphere."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter6_spherical_entropy import (
    Chapter6SphereQuadrature,
    validate_chapter6_sphere_quadrature,
)


@dataclass(frozen=True)
class Chapter6SphericalAnnealedPopulation:
    """All aggregate-length moments summed pointwise on the sphere."""

    quadrature: Chapter6SphereQuadrature
    molecular_density: float
    log_ratios: np.ndarray
    ratios: np.ndarray
    amplitude: float
    aggregate_orientation_density: np.ndarray
    molecular_orientation_density: np.ndarray
    second_moment_orientation_density: np.ndarray
    aggregate_density: float
    second_length_moment: float
    mean_length: float
    tail_gap: float
    apolarity_error: float


def evaluate_chapter6_spherical_annealed_population(
    quadrature: Chapter6SphereQuadrature,
    molecular_density: float,
    log_ratios: np.ndarray,
) -> Chapter6SphericalAnnealedPopulation:
    """Sum `psi_n(u)=a r(u)^n` exactly for every integer `n>=1`."""

    point_count = validate_chapter6_sphere_quadrature(quadrature)
    density = float(molecular_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    logs = np.asarray(log_ratios, dtype=float)
    if logs.shape != (point_count,) or np.any(~np.isfinite(logs)):
        raise ValueError("log_ratios must be one finite full-sphere field")
    apolarity_error = float(
        np.max(np.abs(logs - logs[quadrature.antipodal_indices]))
    )
    if apolarity_error > 1e-12:
        raise ValueError("log_ratios must be apolar")
    maximum = float(np.max(logs))
    if maximum >= 0.0:
        raise ValueError("every annealed log ratio must be strictly negative")

    ratios = np.exp(logs)
    denominators = -np.expm1(logs)
    raw_aggregate = ratios / denominators
    raw_molecular = ratios / denominators**2
    raw_second = ratios * (1.0 + ratios) / denominators**3
    raw_mass = float(np.dot(quadrature.weights, raw_molecular))
    if not np.isfinite(raw_mass) or raw_mass <= 0.0:
        raise ValueError("annealed molecular population underflowed")
    amplitude = float(density / raw_mass)
    aggregate_orientation = amplitude * raw_aggregate
    molecular_orientation = amplitude * raw_molecular
    second_orientation = amplitude * raw_second
    aggregate_density = float(
        np.dot(quadrature.weights, aggregate_orientation)
    )
    second_moment = float(
        np.dot(quadrature.weights, second_orientation)
    )
    return Chapter6SphericalAnnealedPopulation(
        quadrature=quadrature,
        molecular_density=float(
            np.dot(quadrature.weights, molecular_orientation)
        ),
        log_ratios=logs.copy(),
        ratios=ratios,
        amplitude=amplitude,
        aggregate_orientation_density=aggregate_orientation,
        molecular_orientation_density=molecular_orientation,
        second_moment_orientation_density=second_orientation,
        aggregate_density=aggregate_density,
        second_length_moment=second_moment,
        mean_length=float(density / aggregate_density),
        tail_gap=-maximum,
        apolarity_error=apolarity_error,
    )

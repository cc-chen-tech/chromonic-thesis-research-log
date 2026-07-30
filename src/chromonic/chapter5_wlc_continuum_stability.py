"""Fail-closed continuum angular-stability certificates for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc import _orthogonal_similarity_transform


@dataclass(frozen=True)
class Chapter5WLCContinuumCoercivityCertificate:
    """A min-max verdict with every required enclosure recorded explicitly.

    A positive finite Galerkin eigenvalue is only diagnostic unless the finite
    interval, exact stationary source, unresolved tail, low-block transfer,
    and continuum Goldstone quotient have all been enclosed.  Conversely, a
    negative finite mode transfers to the continuum only when its interval,
    source, low block, and quotient are enclosed and its upper bound remains
    negative after those error budgets are added.
    """

    maximum_degree: int
    molecular_density: float
    finite_physical_ratio_lower_bound: float
    finite_physical_ratio_upper_bound: float
    source_error_bound: float
    high_tail_bound: float
    low_block_error_bound: float
    goldstone_quotient_error_bound: float
    total_normalized_error_bound: float
    continuum_lower_ratio: float
    continuum_lower_curvature: float
    continuum_upper_ratio: float
    continuum_upper_curvature: float
    finite_interval_certified: bool
    source_enclosed: bool
    high_tail_enclosed: bool
    low_block_enclosed: bool
    goldstone_quotient_enclosed: bool
    missing_enclosures: tuple[str, ...]
    continuum_identified: bool
    coercive: bool
    negative_discrete_mode: bool
    status: str


def _real(value: object, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or (nonnegative and scalar < 0.0):
        qualifier = "finite and nonnegative" if nonnegative else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return scalar


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def chapter5_wlc_physical_quotient_matrix(
    *,
    susceptibility_metric: object,
    whitened_hessian: object,
    goldstone_tangents: object,
) -> np.ndarray:
    """Rebuild the finite susceptibility-mapped rotational quotient matrix."""

    susceptibility = np.asarray(susceptibility_metric, dtype=float)
    whitened = np.asarray(whitened_hessian, dtype=float)
    tangents = np.asarray(goldstone_tangents, dtype=float)
    if (
        susceptibility.ndim != 2
        or susceptibility.shape[0] != susceptibility.shape[1]
    ):
        raise ValueError("susceptibility_metric must be a square matrix")
    dimension = susceptibility.shape[0]
    if whitened.shape != (dimension, dimension):
        raise ValueError("whitened_hessian must match susceptibility_metric")
    if tangents.shape != (2, dimension):
        raise ValueError("goldstone_tangents must contain two full vectors")
    if any(
        np.any(~np.isfinite(values))
        for values in (susceptibility, whitened, tangents)
    ):
        raise ValueError("physical quotient inputs must be finite")
    susceptibility = 0.5 * (susceptibility + susceptibility.T)
    whitened = 0.5 * (whitened + whitened.T)
    eigenvalues, eigenvectors = np.linalg.eigh(susceptibility)
    if float(np.min(eigenvalues)) <= 0.0:
        raise ValueError("susceptibility_metric must be positive definite")
    half = np.dot(
        eigenvectors * np.sqrt(eigenvalues)[None, :],
        eigenvectors.T,
    )
    mapped = np.dot(half, tangents.T)
    singular_values = np.linalg.svd(mapped, compute_uv=False)
    rank_tolerance = float(
        max(mapped.shape)
        * np.finfo(float).eps
        * max(1.0, float(np.max(singular_values)))
    )
    if float(np.min(singular_values)) <= rank_tolerance:
        raise ValueError("goldstone_tangents must be linearly independent")
    tangent_basis = np.linalg.qr(mapped, mode="complete")[0]
    physical_basis = tangent_basis[:, 2:]
    if not physical_basis.shape[1]:
        raise ValueError("physical quotient must contain at least one direction")
    quotient = _orthogonal_similarity_transform(physical_basis, whitened)
    quotient = np.asarray(0.5 * (quotient + quotient.T), dtype=float)
    quotient.setflags(write=False)
    return quotient


def evaluate_chapter5_wlc_continuum_coercivity(
    *,
    maximum_degree: int,
    molecular_density: float,
    finite_physical_ratio_lower_bound: float,
    finite_physical_ratio_upper_bound: float,
    source_error_bound: float,
    high_tail_bound: float,
    low_block_error_bound: float,
    goldstone_quotient_error_bound: float,
    finite_interval_certified: bool,
    source_enclosed: bool,
    high_tail_enclosed: bool,
    low_block_enclosed: bool,
    goldstone_quotient_enclosed: bool,
) -> Chapter5WLCContinuumCoercivityCertificate:
    """Apply the continuum min-max gate without estimating missing bounds.

    The error terms are normalized by the molecular density, matching the
    Fredholm form ``G/M = I + C``.  This routine deliberately accepts no
    convergence trend or observed finite marginal as a substitute for an
    outward enclosure.
    """

    if isinstance(maximum_degree, (bool, np.bool_)) or not isinstance(
        maximum_degree,
        (Integral, np.integer),
    ):
        raise TypeError("maximum_degree must be a positive even integer")
    maximum = int(maximum_degree)
    if maximum < 2 or maximum % 2:
        raise ValueError("maximum_degree must be a positive even integer")

    density = _real(molecular_density, "molecular_density")
    if density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    lower = _real(
        finite_physical_ratio_lower_bound,
        "finite_physical_ratio_lower_bound",
    )
    upper = _real(
        finite_physical_ratio_upper_bound,
        "finite_physical_ratio_upper_bound",
    )
    if lower > upper:
        raise ValueError(
            "finite_physical_ratio_lower_bound must not exceed the upper bound"
        )
    source_error = _real(
        source_error_bound,
        "source_error_bound",
        nonnegative=True,
    )
    high_tail = _real(
        high_tail_bound,
        "high_tail_bound",
        nonnegative=True,
    )
    low_block = _real(
        low_block_error_bound,
        "low_block_error_bound",
        nonnegative=True,
    )
    quotient_error = _real(
        goldstone_quotient_error_bound,
        "goldstone_quotient_error_bound",
        nonnegative=True,
    )
    interval_flag = _flag(finite_interval_certified, "finite_interval_certified")
    source_flag = _flag(source_enclosed, "source_enclosed")
    tail_flag = _flag(high_tail_enclosed, "high_tail_enclosed")
    low_flag = _flag(low_block_enclosed, "low_block_enclosed")
    quotient_flag = _flag(
        goldstone_quotient_enclosed,
        "goldstone_quotient_enclosed",
    )

    flags = (
        ("finite_interval", interval_flag),
        ("source", source_flag),
        ("high_tail", tail_flag),
        ("low_block", low_flag),
        ("goldstone_quotient", quotient_flag),
    )
    missing = tuple(name for name, closed in flags if not closed)
    total_error = float(source_error + high_tail + low_block + quotient_error)
    lower_ratio = float(lower - total_error)
    lower_curvature = float(density * lower_ratio)
    negative_error = float(source_error + low_block + quotient_error)
    upper_ratio = float(upper + negative_error)
    upper_curvature = float(density * upper_ratio)

    negative = bool(
        interval_flag
        and source_flag
        and low_flag
        and quotient_flag
        and upper_ratio < 0.0
    )
    positive = bool(not negative and not missing and lower_ratio > 0.0)
    identified = bool(negative or positive)
    status = "continuum_coercivity_open"
    if negative:
        status = "negative_discrete_mode_certified"
    elif positive:
        status = "continuum_coercivity_certified"

    return Chapter5WLCContinuumCoercivityCertificate(
        maximum_degree=maximum,
        molecular_density=density,
        finite_physical_ratio_lower_bound=lower,
        finite_physical_ratio_upper_bound=upper,
        source_error_bound=source_error,
        high_tail_bound=high_tail,
        low_block_error_bound=low_block,
        goldstone_quotient_error_bound=quotient_error,
        total_normalized_error_bound=total_error,
        continuum_lower_ratio=lower_ratio,
        continuum_lower_curvature=lower_curvature,
        continuum_upper_ratio=upper_ratio,
        continuum_upper_curvature=upper_curvature,
        finite_interval_certified=interval_flag,
        source_enclosed=source_flag,
        high_tail_enclosed=tail_flag,
        low_block_enclosed=low_flag,
        goldstone_quotient_enclosed=quotient_flag,
        missing_enclosures=missing,
        continuum_identified=identified,
        coercive=positive,
        negative_discrete_mode=negative,
        status=status,
    )

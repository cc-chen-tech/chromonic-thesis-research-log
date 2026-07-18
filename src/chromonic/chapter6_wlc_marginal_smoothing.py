"""WLC occupation-marginal smoothing bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCPopulation,
)
from chromonic.chapter6_continuum_fredholm import (
    Chapter6FredholmFactorization,
)


@dataclass(frozen=True)
class Chapter6OrderedMarginalTailBound:
    """Ordered-phase interaction tail from a certified angular density cap."""

    maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    second_length_moment: float
    density_cap: float
    onsager_magnitude: float
    exact_spectrum_tail_bound: float
    inverse_cube_tail_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6IsotropicWLCTailBound:
    """Exact isotropic WLC susceptibility envelope and interaction tail."""

    maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    persistence_length: float
    diffusion_rate: float
    susceptibility_upper_bound: float
    onsager_magnitude: float
    exact_spectrum_tail_bound: float
    inverse_cube_tail_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6SecondMomentMarginal:
    """Finite transfer-spectrum reconstruction of the weighted WLC marginal."""

    source: Chapter6SphericalWLCPopulation
    spectral_exponents: np.ndarray
    weighted_harmonic_densities: np.ndarray
    normalized_harmonic_coefficients: np.ndarray
    quadrature_values: np.ndarray
    second_moment_reconstruction_error: float
    normalization_error: float
    minimum_density: float
    observed_density_cap: float
    pointwise_nonnegative: bool
    algebraically_closed: bool
    reconstruction_tolerance: float
    status: str


@dataclass(frozen=True)
class Chapter6MarginalSmoothingDiagnostic:
    """Finite-source use of the marginal theorem without continuum promotion."""

    source: Chapter6FredholmFactorization
    marginal: Chapter6SecondMomentMarginal
    ordered_tail: Chapter6OrderedMarginalTailBound
    isotropic_baseline: Chapter6IsotropicWLCTailBound
    finite_physical_margin: float
    exact_bound_to_margin: float
    inverse_cube_bound_to_margin: float
    finite_tail_submargin: bool
    source_continuum_certified: bool
    marginal_cap_continuum_certified: bool
    low_block_continuum_certified: bool
    quotient_continuum_certified: bool
    continuum_coercive: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an even integer at least {minimum}")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def chapter6_ordered_marginal_tail_bound(
    maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
    second_length_moment: float,
    density_cap: float,
) -> Chapter6OrderedMarginalTailBound:
    """Bound the ordered WLC interaction tail by its first unresolved mode."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    density = _positive_real(molecular_density, "molecular_density")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    second_moment = _positive_real(
        second_length_moment,
        "second_length_moment",
    )
    cap = _positive_real(density_cap, "density_cap")

    next_degree = maximum + 2
    magnitude = float(
        -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
    )
    prefactor = float(
        2.0 * excluded_scale * density * second_moment * cap
    )
    exact_tail = float(prefactor * magnitude)
    inverse_cube_tail = float(prefactor / next_degree**3)
    allowance = float(
        128.0
        * np.finfo(float).eps
        * max(1.0, magnitude, next_degree**-3, exact_tail, inverse_cube_tail)
    )
    closed = bool(
        all(
            math.isfinite(value) and value > 0.0
            for value in (magnitude, prefactor, exact_tail, inverse_cube_tail)
        )
        and magnitude <= next_degree**-3 + allowance
        and exact_tail <= inverse_cube_tail + allowance
    )
    return Chapter6OrderedMarginalTailBound(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        second_length_moment=second_moment,
        density_cap=cap,
        onsager_magnitude=magnitude,
        exact_spectrum_tail_bound=exact_tail,
        inverse_cube_tail_bound=inverse_cube_tail,
        closed=closed,
        status=(
            "chapter6_ordered_marginal_tail_bound_closed"
            if closed
            else "chapter6_ordered_marginal_tail_bound_not_closed"
        ),
    )


def chapter6_isotropic_wlc_tail_bound(
    maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
    persistence_length: float,
) -> Chapter6IsotropicWLCTailBound:
    """Bound the isotropic WLC interaction tail using rotational diffusion."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    density = _positive_real(molecular_density, "molecular_density")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    persistence = _positive_real(persistence_length, "persistence_length")

    next_degree = maximum + 2
    diffusion_rate = float(
        next_degree * (next_degree + 1.0) / (2.0 * persistence)
    )
    susceptibility_upper = float(2.0 * density / diffusion_rate)
    magnitude = float(
        -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
    )
    exact_tail = float(
        2.0
        * excluded_scale
        * density
        * magnitude
        * susceptibility_upper
    )
    inverse_cube_tail = float(
        8.0
        * excluded_scale
        * density**2
        * persistence
        / (next_degree**4 * (next_degree + 1.0))
    )
    allowance = float(
        128.0
        * np.finfo(float).eps
        * max(
            1.0,
            magnitude,
            next_degree**-3,
            exact_tail,
            inverse_cube_tail,
        )
    )
    closed = bool(
        all(
            math.isfinite(value) and value > 0.0
            for value in (
                diffusion_rate,
                susceptibility_upper,
                magnitude,
                exact_tail,
                inverse_cube_tail,
            )
        )
        and magnitude <= next_degree**-3 + allowance
        and exact_tail <= inverse_cube_tail + allowance
    )
    return Chapter6IsotropicWLCTailBound(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        molecular_density=density,
        angular_excluded_scale=excluded_scale,
        persistence_length=persistence,
        diffusion_rate=diffusion_rate,
        susceptibility_upper_bound=susceptibility_upper,
        onsager_magnitude=magnitude,
        exact_spectrum_tail_bound=exact_tail,
        inverse_cube_tail_bound=inverse_cube_tail,
        closed=closed,
        status=(
            "chapter6_isotropic_wlc_tail_bound_closed"
            if closed
            else "chapter6_isotropic_wlc_tail_bound_not_closed"
        ),
    )


def _geometric_mass_and_second(
    exponents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ratios = np.exp(exponents)
    denominators = -np.expm1(exponents)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        masses = ratios / denominators**2
        second = ratios * (1.0 + ratios) / denominators**3
    if np.any(~np.isfinite(masses)) or np.any(~np.isfinite(second)):
        raise ValueError("annealed marginal spectral moments must be finite")
    return masses, second


def evaluate_chapter6_second_moment_marginal(
    population: Chapter6SphericalWLCPopulation,
    reconstruction_tolerance: float = 5e-10,
) -> Chapter6SecondMomentMarginal:
    """Reconstruct the extra-length-weighted segment marginal in harmonics."""

    if not isinstance(population, Chapter6SphericalWLCPopulation):
        raise TypeError("population must be a Chapter6SphericalWLCPopulation")
    if isinstance(reconstruction_tolerance, (bool, np.bool_)) or not isinstance(
        reconstruction_tolerance,
        (Real, np.integer, np.floating),
    ):
        raise TypeError("reconstruction_tolerance must be a finite positive real")
    tolerance = float(reconstruction_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("reconstruction_tolerance must be a finite positive real")

    propagator = population.propagator
    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    if eigenvalues.ndim != 1 or eigenvectors.shape != (
        len(eigenvalues),
        len(eigenvalues),
    ):
        raise ValueError("marginal transfer spectrum dimensions must agree")
    if np.any(~np.isfinite(eigenvalues)) or np.any(~np.isfinite(eigenvectors)):
        raise ValueError("marginal transfer spectrum must be finite")
    multiplier = float(population.lambda_effective)
    if not math.isfinite(multiplier):
        raise ValueError("marginal population multiplier must be finite")
    exponents = eigenvalues - multiplier
    if np.any(~np.isfinite(exponents)):
        raise ValueError("marginal spectral exponents must be finite")
    if float(np.max(exponents)) >= 0.0:
        raise ValueError("marginal annealed spectrum must be normalizable")

    masses, _ = _geometric_mass_and_second(exponents)
    gaps = exponents[:, None] - exponents[None, :]
    pole_distance = np.minimum(
        np.abs(exponents[:, None]),
        np.abs(exponents[None, :]),
    )
    near = np.abs(gaps) <= np.sqrt(np.finfo(float).eps) * np.maximum(
        pole_distance,
        np.finfo(float).tiny,
    )
    divided_mass = np.empty_like(gaps)
    numerator = masses[:, None] - masses[None, :]
    np.divide(numerator, gaps, out=divided_mass, where=~near)
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    _, midpoint_second = _geometric_mass_and_second(midpoint[near])
    divided_mass[near] = midpoint_second

    basis = propagator.basis
    gaunt = np.asarray(basis.gaunt_tensors, dtype=float)
    basis_values = np.asarray(basis.basis_values, dtype=float)
    weights = np.asarray(basis.quadrature.weights, dtype=float)
    dimension = len(eigenvalues)
    if gaunt.ndim != 3 or gaunt.shape[1:] != (dimension, dimension):
        raise ValueError("marginal Gaunt tensors must match the transfer spectrum")
    if basis_values.shape[0] != gaunt.shape[0]:
        raise ValueError("marginal harmonic values and Gaunt tensors must agree")
    if weights.shape != (basis_values.shape[1],):
        raise ValueError("marginal quadrature dimensions must agree")
    arrays = (gaunt, basis_values, weights, divided_mass)
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("marginal harmonic reconstruction inputs must be finite")

    amplitude = _positive_real(population.amplitude, "population amplitude")
    second_moment = _positive_real(
        population.second_length_moment,
        "population second_length_moment",
    )
    projections = eigenvectors[0, :]
    transformed = np.einsum(
        "ia,cij,jb->cab",
        eigenvectors,
        gaunt,
        eigenvectors,
        optimize=True,
    )
    weighted_modes = amplitude * np.einsum(
        "i,j,ij,cij->c",
        projections,
        projections,
        divided_mass,
        transformed,
        optimize=True,
    )
    if np.any(~np.isfinite(weighted_modes)):
        raise ValueError("weighted marginal harmonic densities must be finite")

    reconstruction_error = float(abs(weighted_modes[0] - second_moment))
    reconstruction_allowance = float(
        tolerance * max(1.0, abs(second_moment), abs(weighted_modes[0]))
    )
    if reconstruction_error > reconstruction_allowance:
        raise RuntimeError("the constant-mode second moment did not close")
    normalized = weighted_modes / second_moment
    values = np.dot(normalized, basis_values)
    normalization_error = float(abs(np.dot(values, weights) - 1.0))
    minimum = float(np.min(values))
    cap = float(np.max(values))
    diagnostics = (
        reconstruction_error,
        normalization_error,
        minimum,
        cap,
    )
    if any(not math.isfinite(value) for value in diagnostics):
        raise ValueError("derived marginal diagnostics must be finite")
    zero_allowance = float(
        256.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(values))))
    )
    algebraically_closed = bool(
        reconstruction_error <= reconstruction_allowance
        and normalization_error <= tolerance
        and cap > 0.0
    )
    return Chapter6SecondMomentMarginal(
        source=population,
        spectral_exponents=_readonly(exponents),
        weighted_harmonic_densities=_readonly(weighted_modes),
        normalized_harmonic_coefficients=_readonly(normalized),
        quadrature_values=_readonly(values),
        second_moment_reconstruction_error=reconstruction_error,
        normalization_error=normalization_error,
        minimum_density=minimum,
        observed_density_cap=cap,
        pointwise_nonnegative=bool(minimum >= -zero_allowance),
        algebraically_closed=algebraically_closed,
        reconstruction_tolerance=tolerance,
        status=(
            "chapter6_second_moment_marginal_reconstructed"
            if algebraically_closed
            else "chapter6_second_moment_marginal_reconstruction_failed"
        ),
    )


def evaluate_chapter6_marginal_smoothing_diagnostic(
    factorization: Chapter6FredholmFactorization,
) -> Chapter6MarginalSmoothingDiagnostic:
    """Evaluate the WLC smoothing theorem on one finite authoritative source."""

    if not isinstance(factorization, Chapter6FredholmFactorization):
        raise TypeError("factorization must be a Chapter6FredholmFactorization")
    if not factorization.closed:
        raise ValueError("factorization must be closed")

    generalized = factorization.source
    phase = generalized.source.reduced_hessian.source
    state = phase.state
    population = state.population
    phase_residual = float(phase.max_abs_residual)
    pressure_error = float(state.pressure_identity_error)
    tail_exponent = float(population.tail_exponent)
    source_diagnostics = (phase_residual, pressure_error, tail_exponent)
    if any(not math.isfinite(value) for value in source_diagnostics):
        raise ValueError("finite-source phase diagnostics must be finite")
    if phase_residual > 1e-7:
        raise ValueError("finite-source phase must be stationary")
    if abs(pressure_error) > 1e-8:
        raise ValueError("finite-source pressure identity must be closed")
    if tail_exponent >= 0.0:
        raise ValueError("finite-source annealed spectrum must be normalizable")

    density = _positive_real(
        factorization.molecular_density,
        "factorization molecular_density",
    )
    state_density = _positive_real(
        state.target_molecular_density,
        "source molecular_density",
    )
    density_allowance = float(
        256.0
        * np.finfo(float).eps
        * max(1.0, density, state_density)
    )
    if abs(density - state_density) > density_allowance:
        raise ValueError("factorization and source densities must agree")
    maximum_degree = _even_degree(
        state.basis.maximum_degree,
        "source maximum_degree",
    )
    excluded_scale = _positive_real(
        state.geometry.angular_excluded_scale,
        "source angular_excluded_scale",
    )
    second_moment = _positive_real(
        population.second_length_moment,
        "source second_length_moment",
    )
    persistence = _positive_real(
        population.propagator.persistence_length,
        "source persistence_length",
    )
    margin = _positive_real(
        factorization.finite_physical_ratio,
        "finite physical margin",
    )

    marginal = evaluate_chapter6_second_moment_marginal(population)
    if not marginal.algebraically_closed:
        raise ValueError("finite-source marginal reconstruction must close")
    ordered = chapter6_ordered_marginal_tail_bound(
        maximum_degree,
        density,
        excluded_scale,
        second_moment,
        marginal.observed_density_cap,
    )
    isotropic = chapter6_isotropic_wlc_tail_bound(
        maximum_degree,
        density,
        excluded_scale,
        persistence,
    )
    if not ordered.closed or not isotropic.closed:
        raise ValueError("WLC marginal smoothing tail theorems must close")
    exact_ratio = float(ordered.exact_spectrum_tail_bound / margin)
    inverse_cube_ratio = float(ordered.inverse_cube_tail_bound / margin)
    if any(
        not math.isfinite(value) or value <= 0.0
        for value in (exact_ratio, inverse_cube_ratio)
    ):
        raise ValueError("derived marginal smoothing ratios must be finite")
    ratio_allowance = float(
        128.0
        * np.finfo(float).eps
        * max(1.0, exact_ratio, inverse_cube_ratio)
    )
    if exact_ratio > inverse_cube_ratio + ratio_allowance:
        raise ValueError("exact marginal tail must obey its inverse-cube bound")

    return Chapter6MarginalSmoothingDiagnostic(
        source=factorization,
        marginal=marginal,
        ordered_tail=ordered,
        isotropic_baseline=isotropic,
        finite_physical_margin=margin,
        exact_bound_to_margin=exact_ratio,
        inverse_cube_bound_to_margin=inverse_cube_ratio,
        finite_tail_submargin=bool(inverse_cube_ratio < 1.0),
        source_continuum_certified=False,
        marginal_cap_continuum_certified=False,
        low_block_continuum_certified=False,
        quotient_continuum_certified=False,
        continuum_coercive=False,
        status="chapter6_marginal_smoothing_finite_source_diagnostic",
    )

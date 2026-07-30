"""Analytic interaction-weighted tail bounds for the Chapter 6 WLC Hessian."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_continuum_fredholm import (
    Chapter6FredholmFactorization,
)


@dataclass(frozen=True)
class Chapter6OnsagerWeightedTailBound:
    """Exact partial Onsager tail plus a rigorous inverse-cube remainder."""

    maximum_degree: int
    terminal_degree: int
    degrees: np.ndarray
    eigenvalues: np.ndarray
    weighted_terms: np.ndarray
    partial_weighted_tail: float
    analytic_remainder_bound: float
    recurrence_tail_upper_bound: float
    universal_tail_upper_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6HighModeGeneratorEmbedding:
    """Operator embedding of high interaction-energy modes into the WLC field."""

    molecular_density: float
    angular_excluded_scale: float
    low_maximum_degree: int
    finite_maximum_degree: int
    terminal_degree: int
    interaction_prefactor: float
    finite_degrees: np.ndarray
    finite_weighted_terms: np.ndarray
    finite_weighted_sum: float
    continuum_tail: Chapter6OnsagerWeightedTailBound
    all_high_tail: Chapter6OnsagerWeightedTailBound
    finite_embedding_squared_upper: float
    continuum_embedding_squared_upper: float
    total_embedding_squared_upper: float
    finite_embedding_upper: float
    continuum_embedding_upper: float
    total_embedding_upper: float
    decomposition_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.continuum_tail.closed
            and self.all_high_tail.closed
            and self.decomposition_closed
            and self.status
            == "chapter6_high_mode_generator_embedding_closed"
        )


@dataclass(frozen=True)
class Chapter6AnnealedSecondMomentBound:
    """Second chain-length moment envelope from the largest geometric ratio."""

    molecular_density: float
    tail_exponent: float
    dominant_ratio: float
    second_length_moment_upper_bound: float
    status: str


@dataclass(frozen=True)
class Chapter6PositiveBlockCompletion:
    """Algebraic coercivity consequence for one exact positive block split."""

    molecular_density: float
    low_sector_upper_bound: float
    high_sector_upper_bound: float
    total_spectral_upper_bound: float
    lower_curvature_ratio: float
    lower_curvature: float
    algebraically_coercive: bool
    status: str


@dataclass(frozen=True)
class Chapter6InteractionTailDiagnostic:
    """Finite-source evaluation of the universal continuum tail inequality."""

    source: Chapter6FredholmFactorization
    onsager_tail: Chapter6OnsagerWeightedTailBound
    annealed_moment_bound: Chapter6AnnealedSecondMomentBound
    observed_second_length_moment: float
    observed_moment_tail_bound: float
    scalar_envelope_tail_bound: float
    finite_physical_margin: float
    observed_bound_to_margin: float
    envelope_bound_to_margin: float
    first_even_envelope_cutoff: int
    low_block_continuum_certified: bool
    source_continuum_certified: bool
    quotient_continuum_certified: bool
    continuum_coercive: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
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


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def chapter6_onsager_weighted_tail_bound(
    maximum_degree: int,
    terminal_degree: int = 4096,
) -> Chapter6OnsagerWeightedTailBound:
    """Bound ``sum_{even l>L} (2l+1)(-kappa_l)`` without a fitted tail."""

    maximum = _even_degree(maximum_degree, "maximum_degree")
    terminal = _even_degree(terminal_degree, "terminal_degree")
    if terminal <= maximum:
        raise ValueError("terminal_degree must be greater than maximum_degree")

    degrees = np.arange(maximum + 2, terminal + 1, 2, dtype=int)
    eigenvalues = np.asarray(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    weighted_terms = (2.0 * degrees.astype(float) + 1.0) * (-eigenvalues)
    partial = float(np.sum(weighted_terms))
    remainder = float(1.0 / terminal + 1.0 / (4.0 * terminal**2))
    recurrence_upper = float(partial + remainder)
    universal_upper = float(
        1.0 / maximum + 1.0 / (4.0 * maximum**2)
    )
    inverse_cube_defects = (-eigenvalues) - degrees.astype(float) ** -3
    scalars = (partial, remainder, recurrence_upper, universal_upper)
    if any(not math.isfinite(value) for value in scalars):
        raise ValueError("derived Onsager tail bounds must be finite")
    allowance = float(
        512.0
        * np.finfo(float).eps
        * max(1, len(degrees))
        * max(1.0, *(abs(value) for value in scalars))
    )
    closed = bool(
        np.all(np.isfinite(eigenvalues))
        and np.all(eigenvalues < 0.0)
        and np.all(weighted_terms > 0.0)
        and np.all(inverse_cube_defects <= allowance)
        and partial > 0.0
        and remainder > 0.0
        and partial < recurrence_upper
        and recurrence_upper <= universal_upper + allowance
    )
    return Chapter6OnsagerWeightedTailBound(
        maximum_degree=maximum,
        terminal_degree=terminal,
        degrees=_readonly(degrees),
        eigenvalues=_readonly(eigenvalues),
        weighted_terms=_readonly(weighted_terms),
        partial_weighted_tail=partial,
        analytic_remainder_bound=remainder,
        recurrence_tail_upper_bound=recurrence_upper,
        universal_tail_upper_bound=universal_upper,
        closed=closed,
        status=(
            "chapter6_onsager_weighted_tail_bound_closed"
            if closed
            else "chapter6_onsager_weighted_tail_bound_not_closed"
        ),
    )


def _outward_nonnegative(value: float, name: str) -> float:
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return math.nextafter(scalar, math.inf)


def evaluate_chapter6_high_mode_generator_embedding(
    molecular_density: float,
    angular_excluded_scale: float,
    low_maximum_degree: int = 6,
    finite_maximum_degree: int = 60,
    terminal_degree: int = 4096,
) -> Chapter6HighModeGeneratorEmbedding:
    """Bound all generator shifts above one low even-degree sector.

    In the normalized apolar Legendre basis,
    ``||sqrt(2l+1) P_l||_infinity = sqrt(2l+1)``.  Cauchy-Schwarz therefore
    maps a unit interaction-energy vector into a multiplication operator with
    squared norm at most
    ``2 d M sum_l (2l+1)(-kappa_l)``.
    """

    density = _positive_real(molecular_density, "molecular_density")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    low = _even_degree(low_maximum_degree, "low_maximum_degree")
    finite = _even_degree(
        finite_maximum_degree,
        "finite_maximum_degree",
    )
    terminal = _even_degree(terminal_degree, "terminal_degree")
    if finite <= low:
        raise ValueError(
            "finite_maximum_degree must exceed low_maximum_degree"
        )
    if terminal <= finite:
        raise ValueError(
            "terminal_degree must exceed finite_maximum_degree"
        )

    finite_degrees = np.arange(low + 2, finite + 1, 2, dtype=int)
    finite_eigenvalues = np.asarray(
        [
            chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in finite_degrees
        ],
        dtype=float,
    )
    finite_terms = (
        2.0 * finite_degrees.astype(float) + 1.0
    ) * (-finite_eigenvalues)
    finite_sum = float(np.sum(finite_terms))
    continuum_tail = chapter6_onsager_weighted_tail_bound(
        finite,
        terminal_degree=terminal,
    )
    all_high_tail = chapter6_onsager_weighted_tail_bound(
        low,
        terminal_degree=terminal,
    )
    prefactor = float(2.0 * excluded * density)
    finite_squared = _outward_nonnegative(
        prefactor * finite_sum,
        "finite embedding squared bound",
    )
    continuum_squared = _outward_nonnegative(
        prefactor * continuum_tail.recurrence_tail_upper_bound,
        "continuum embedding squared bound",
    )
    total_squared = _outward_nonnegative(
        finite_squared + continuum_squared,
        "total embedding squared bound",
    )
    finite_embedding = _outward_nonnegative(
        math.sqrt(finite_squared),
        "finite embedding bound",
    )
    continuum_embedding = _outward_nonnegative(
        math.sqrt(continuum_squared),
        "continuum embedding bound",
    )
    total_embedding = _outward_nonnegative(
        math.sqrt(total_squared),
        "total embedding bound",
    )
    allowance = float(
        1024.0
        * np.finfo(float).eps
        * max(
            1.0,
            total_squared,
            prefactor * all_high_tail.universal_tail_upper_bound,
        )
    )
    decomposition_closed = bool(
        continuum_tail.closed
        and all_high_tail.closed
        and len(finite_degrees) > 0
        and np.all(np.isfinite(finite_terms))
        and np.all(finite_terms > 0.0)
        and finite_sum > 0.0
        and total_squared
        <= prefactor * all_high_tail.universal_tail_upper_bound + allowance
    )
    return Chapter6HighModeGeneratorEmbedding(
        molecular_density=density,
        angular_excluded_scale=excluded,
        low_maximum_degree=low,
        finite_maximum_degree=finite,
        terminal_degree=terminal,
        interaction_prefactor=prefactor,
        finite_degrees=_readonly(finite_degrees),
        finite_weighted_terms=_readonly(finite_terms),
        finite_weighted_sum=finite_sum,
        continuum_tail=continuum_tail,
        all_high_tail=all_high_tail,
        finite_embedding_squared_upper=finite_squared,
        continuum_embedding_squared_upper=continuum_squared,
        total_embedding_squared_upper=total_squared,
        finite_embedding_upper=finite_embedding,
        continuum_embedding_upper=continuum_embedding,
        total_embedding_upper=total_embedding,
        decomposition_closed=decomposition_closed,
        status=(
            "chapter6_high_mode_generator_embedding_closed"
            if decomposition_closed
            else "chapter6_high_mode_generator_embedding_not_closed"
        ),
    )


def chapter6_annealed_second_moment_bound(
    molecular_density: float,
    tail_exponent: float,
) -> Chapter6AnnealedSecondMomentBound:
    """Apply ``M2 <= M(1+r)/(1-r)`` for ``r=exp(tau)<1``."""

    density = _positive_real(molecular_density, "molecular_density")
    if isinstance(tail_exponent, (bool, np.bool_)) or not isinstance(
        tail_exponent,
        (Real, np.integer, np.floating),
    ):
        raise TypeError("tail_exponent must be a finite negative real scalar")
    exponent = float(tail_exponent)
    if not math.isfinite(exponent) or exponent >= 0.0:
        raise ValueError("tail_exponent must be a finite negative real scalar")
    ratio = float(math.exp(exponent))
    second_upper = float(density * (1.0 + ratio) / (1.0 - ratio))
    if (
        not math.isfinite(ratio)
        or not 0.0 <= ratio < 1.0
        or not math.isfinite(second_upper)
        or second_upper <= 0.0
    ):
        raise ValueError("derived annealed second-moment bound must be finite")
    return Chapter6AnnealedSecondMomentBound(
        molecular_density=density,
        tail_exponent=exponent,
        dominant_ratio=ratio,
        second_length_moment_upper_bound=second_upper,
        status="chapter6_annealed_second_moment_bound_closed",
    )


def evaluate_chapter6_positive_block_completion(
    molecular_density: float,
    low_sector_upper_bound: float,
    high_sector_upper_bound: float,
) -> Chapter6PositiveBlockCompletion:
    """Apply ``||D|| <= alpha + delta`` for an exact positive block split."""

    density = _positive_real(molecular_density, "molecular_density")
    low = _nonnegative_real(low_sector_upper_bound, "low_sector_upper_bound")
    high = _nonnegative_real(
        high_sector_upper_bound,
        "high_sector_upper_bound",
    )
    total = float(low + high)
    lower_ratio = float(1.0 - total)
    lower_curvature = float(density * lower_ratio)
    if any(
        not math.isfinite(value)
        for value in (total, lower_ratio, lower_curvature)
    ):
        raise ValueError("derived positive-block bounds must be finite")
    coercive = bool(lower_ratio > 0.0)
    return Chapter6PositiveBlockCompletion(
        molecular_density=density,
        low_sector_upper_bound=low,
        high_sector_upper_bound=high,
        total_spectral_upper_bound=total,
        lower_curvature_ratio=lower_ratio,
        lower_curvature=lower_curvature,
        algebraically_coercive=coercive,
        status=(
            "chapter6_block_completion_algebraically_coercive"
            if coercive
            else "chapter6_block_completion_not_coercive"
        ),
    )


def _first_even_envelope_cutoff(prefactor: float, margin: float) -> int:
    discriminant = float(prefactor**2 + prefactor * margin)
    if not math.isfinite(discriminant) or discriminant < 0.0:
        raise ValueError("derived cutoff discriminant must be finite")
    root = float((prefactor + math.sqrt(discriminant)) / (2.0 * margin))
    if not math.isfinite(root):
        raise ValueError("derived cutoff root must be finite")
    cutoff = max(2, 2 * int(math.ceil(root / 2.0)))
    while prefactor * (1.0 / cutoff + 1.0 / (4.0 * cutoff**2)) >= margin:
        cutoff += 2
    return cutoff


def evaluate_chapter6_interaction_tail_diagnostic(
    factorization: Chapter6FredholmFactorization,
    terminal_degree: int = 4096,
) -> Chapter6InteractionTailDiagnostic:
    """Evaluate the theorem with a finite source without certifying its limit."""

    if not isinstance(factorization, Chapter6FredholmFactorization):
        raise TypeError("factorization must be a Chapter6FredholmFactorization")
    if not factorization.closed:
        raise ValueError("factorization must be closed")

    generalized = factorization.source
    phase = generalized.source.reduced_hessian.source
    state = phase.state
    population = state.population
    maximum_degree = int(state.basis.maximum_degree)
    if maximum_degree < 2 or maximum_degree % 2:
        raise ValueError("source maximum degree must be positive and even")
    tail_exponent = float(population.tail_exponent)
    if not math.isfinite(tail_exponent) or tail_exponent >= 0.0:
        raise ValueError("source tail exponent must be finite and negative")

    tail = chapter6_onsager_weighted_tail_bound(
        maximum_degree,
        terminal_degree=terminal_degree,
    )
    if not tail.closed:
        raise ValueError("Onsager weighted tail bound must be closed")
    density = _positive_real(
        factorization.molecular_density,
        "molecular_density",
    )
    state_density = _positive_real(
        state.target_molecular_density,
        "source molecular density",
    )
    density_tolerance = float(
        256.0
        * np.finfo(float).eps
        * max(1.0, abs(density), abs(state_density))
    )
    if abs(density - state_density) > density_tolerance:
        raise ValueError("source and factorization molecular densities must agree")
    excluded_scale = _positive_real(
        state.geometry.angular_excluded_scale,
        "angular_excluded_scale",
    )
    observed_second = _positive_real(
        population.second_length_moment,
        "observed second length moment",
    )
    moment_bound = chapter6_annealed_second_moment_bound(
        density,
        tail_exponent,
    )
    moment_allowance = float(
        512.0
        * np.finfo(float).eps
        * max(
            1.0,
            observed_second,
            moment_bound.second_length_moment_upper_bound,
        )
    )
    if (
        observed_second
        > moment_bound.second_length_moment_upper_bound + moment_allowance
    ):
        raise ValueError("observed second length moment exceeds its envelope")

    margin = _positive_real(
        factorization.finite_physical_ratio,
        "finite physical margin",
    )
    interaction_scale = float(2.0 * excluded_scale * density)
    observed_tail = float(
        interaction_scale
        * observed_second
        * tail.recurrence_tail_upper_bound
    )
    envelope_tail = float(
        interaction_scale
        * moment_bound.second_length_moment_upper_bound
        * tail.recurrence_tail_upper_bound
    )
    observed_ratio = float(observed_tail / margin)
    envelope_ratio = float(envelope_tail / margin)
    envelope_prefactor = float(
        interaction_scale * moment_bound.second_length_moment_upper_bound
    )
    first_even = _first_even_envelope_cutoff(envelope_prefactor, margin)
    diagnostics = (
        interaction_scale,
        observed_tail,
        envelope_tail,
        observed_ratio,
        envelope_ratio,
        envelope_prefactor,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in diagnostics):
        raise ValueError("derived interaction tail diagnostics must be finite")
    tail_allowance = float(
        interaction_scale
        * tail.recurrence_tail_upper_bound
        * moment_allowance
    )
    if envelope_tail + tail_allowance < observed_tail:
        raise ValueError("scalar envelope must dominate the observed-moment bound")

    return Chapter6InteractionTailDiagnostic(
        source=factorization,
        onsager_tail=tail,
        annealed_moment_bound=moment_bound,
        observed_second_length_moment=observed_second,
        observed_moment_tail_bound=observed_tail,
        scalar_envelope_tail_bound=envelope_tail,
        finite_physical_margin=margin,
        observed_bound_to_margin=observed_ratio,
        envelope_bound_to_margin=envelope_ratio,
        first_even_envelope_cutoff=first_even,
        low_block_continuum_certified=False,
        source_continuum_certified=False,
        quotient_continuum_certified=False,
        continuum_coercive=False,
        status="chapter6_interaction_tail_finite_source_diagnostic",
    )

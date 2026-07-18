"""WLC occupation-marginal smoothing bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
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

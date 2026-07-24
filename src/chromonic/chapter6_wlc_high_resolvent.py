"""Diffusion-weighted high-sector resolvent bounds for the Chapter 6 WLC."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_wlc_source_tail import (
    Chapter6ProjectedGeneratorIsolation,
    _axisymmetric_generator,
)


@dataclass(frozen=True)
class Chapter6WLCHighResolventBound:
    """Conditional Riesz-resolvent bound above one Legendre cutoff."""

    maximum_degree: int
    next_even_degree: int
    persistence_length: float
    diffusion_floor: float
    exact_gap_lower: float
    operator_ball_radius: float
    uniform_gap_lower: float
    contour_fraction: float
    contour_radius: float
    principal_eigenvalue_lower: float
    high_block_spectral_upper: float
    high_block_margin_lower: float
    low_high_coupling_norm_upper: float
    full_resolvent_norm_upper: float
    bare_high_resolvent_norm_upper: float
    high_row_resolvent_norm_upper: float
    high_projector_row_norm_upper: float
    diffusion_dominated: bool
    operator_ball_enclosed: bool
    high_block_resolvent_closed: bool
    conditional_only: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.diffusion_dominated
            and self.operator_ball_enclosed
            and self.high_block_resolvent_closed
            and self.conditional_only
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_high_resolvent_conditional"
        )


def _contour_fraction(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("contour_fraction must be a finite real scalar")
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 0.5:
        raise ValueError("contour_fraction must lie in (0, 1/2]")
    return fraction


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def _outward_rounding_allowance(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    return float(
        4096.0
        * np.finfo(float).eps
        * max(1, matrix.size)
        * max(1.0, float(np.max(np.abs(matrix), initial=0.0)))
    )


def _gershgorin_spectral_upper(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    diagonal = np.diag(matrix)
    rows = diagonal + np.sum(np.abs(matrix), axis=1) - np.abs(diagonal)
    upper = float(np.max(rows) + _outward_rounding_allowance(matrix))
    return math.nextafter(upper, math.inf)


def _induced_two_norm_upper(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    if matrix.size == 0:
        return 0.0
    one = float(np.max(np.sum(np.abs(matrix), axis=0), initial=0.0))
    infinity = float(
        np.max(np.sum(np.abs(matrix), axis=1), initial=0.0)
    )
    upper = float(
        math.sqrt(one * infinity) + _outward_rounding_allowance(matrix)
    )
    return math.nextafter(upper, math.inf)


def evaluate_chapter6_wlc_high_resolvent_bound(
    isolation: Chapter6ProjectedGeneratorIsolation,
    contour_fraction: float = 0.5,
    operator_ball_radius: float = 0.0,
) -> Chapter6WLCHighResolventBound:
    """Exploit rotational diffusion in the omitted angular sector.

    Write the exact transfer generator in low/high Legendre blocks at degree
    ``L``.  On the high block, rotational diffusion is at most

    ``-(L+2)(L+3)/(2 l_p)``.

    The projected field and the supplied source uncertainty then give an
    upper spectral bound for ``QGQ``.  On a Riesz circle around the exact
    principal eigenvalue, the high row of the full resolvent follows from

    ``Q R(z) = (z-QGQ)^(-1) [Q + QGP P R(z)]``.

    This is a conditional generator theorem: it consumes the source-tail and
    gap assumptions already recorded by ``isolation``.  It does not promote
    the nonlinear continuum source or its free-energy Hessian to certified
    status.
    """

    if not isinstance(isolation, Chapter6ProjectedGeneratorIsolation):
        raise TypeError(
            "isolation must be a Chapter6ProjectedGeneratorIsolation"
        )
    if not isolation.closed:
        raise ValueError("isolation must be closed")
    if not isolation.conditional_gap_positive:
        raise ValueError("isolation must have a positive conditional gap")
    fraction = _contour_fraction(contour_fraction)
    ball_radius = _nonnegative_real(
        operator_ball_radius,
        "operator_ball_radius",
    )

    maximum = int(isolation.maximum_degree)
    next_degree = maximum + 2
    persistence = float(isolation.persistence_length)
    diffusion_floor = float(
        next_degree * (next_degree + 1.0) / (2.0 * persistence)
    )
    exact_gap = float(isolation.conditional_exact_gap_lower_bound)
    uniform_gap = float(exact_gap - 2.0 * ball_radius)
    if uniform_gap <= 0.0:
        raise ValueError("operator ball exhausts the conditional spectral gap")
    radius = float(fraction * uniform_gap)
    spectral_distance = float(min(radius, uniform_gap - radius))
    if spectral_distance <= 0.0:
        raise ValueError("Riesz contour must remain inside the exact gap")

    uncertainty = float(isolation.total_potential_uncertainty)
    principal_lower = float(
        isolation.projected_top_eigenvalue - uncertainty - ball_radius
    )
    high_upper = float(
        isolation.high_block_upper_bound + uncertainty + ball_radius
    )
    high_margin = float(principal_lower - radius - high_upper)
    if not math.isfinite(high_margin) or high_margin <= 0.0:
        raise ValueError("the high-block margin must be positive")

    coupling = float(
        isolation.cross_block_operator_norm + uncertainty + ball_radius
    )
    full_resolvent = float(1.0 / spectral_distance)
    bare_high_resolvent = float(1.0 / high_margin)
    high_row_resolvent = float(
        bare_high_resolvent * (1.0 + coupling * full_resolvent)
    )
    high_projector_row = float(radius * high_row_resolvent)
    derived = (
        diffusion_floor,
        exact_gap,
        uniform_gap,
        ball_radius,
        radius,
        principal_lower,
        high_upper,
        high_margin,
        coupling,
        full_resolvent,
        bare_high_resolvent,
        high_row_resolvent,
        high_projector_row,
    )
    if any(not math.isfinite(value) for value in derived):
        raise ValueError("derived high-resolvent bounds must be finite")

    diffusion_dominated = bool(
        math.isclose(
            isolation.high_block_upper_bound,
            -diffusion_floor + isolation.projected_field_linf_bound,
            rel_tol=5e-14,
            abs_tol=5e-14,
        )
        and high_margin > 0.0
    )
    ball_enclosed = bool(
        uniform_gap > 0.0
        and math.isclose(
            uniform_gap,
            exact_gap - 2.0 * ball_radius,
            rel_tol=5e-15,
            abs_tol=5e-15,
        )
    )
    high_closed = bool(
        isolation.source_tail.closed
        and isolation.conditional_gap_positive
        and uniform_gap > radius > 0.0
        and spectral_distance > 0.0
        and coupling >= uncertainty >= 0.0
        and high_row_resolvent >= bare_high_resolvent
        and high_projector_row == radius * high_row_resolvent
    )
    status = (
        "chapter6_wlc_high_resolvent_conditional"
        if diffusion_dominated and high_closed
        else "chapter6_wlc_high_resolvent_not_closed"
    )
    return Chapter6WLCHighResolventBound(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        persistence_length=persistence,
        diffusion_floor=diffusion_floor,
        exact_gap_lower=exact_gap,
        operator_ball_radius=ball_radius,
        uniform_gap_lower=uniform_gap,
        contour_fraction=fraction,
        contour_radius=radius,
        principal_eigenvalue_lower=principal_lower,
        high_block_spectral_upper=high_upper,
        high_block_margin_lower=high_margin,
        low_high_coupling_norm_upper=coupling,
        full_resolvent_norm_upper=full_resolvent,
        bare_high_resolvent_norm_upper=bare_high_resolvent,
        high_row_resolvent_norm_upper=high_row_resolvent,
        high_projector_row_norm_upper=high_projector_row,
        diffusion_dominated=diffusion_dominated,
        operator_ball_enclosed=ball_enclosed,
        high_block_resolvent_closed=high_closed,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=status,
    )


def evaluate_chapter6_wlc_nested_high_resolvent_bound(
    source_isolation: Chapter6ProjectedGeneratorIsolation,
    low_maximum_degree: int,
    field_coefficients: object,
    tail_split_degree: int,
    contour_fraction: float = 0.5,
    operator_ball_radius: float = 0.0,
) -> Chapter6WLCHighResolventBound:
    """Keep known source modes exact inside a lower angular split.

    ``source_isolation`` encloses an infinite source around a finite field of
    degree ``F``.  For a lower projector ``P_J``, this routine retains the
    complete known field in a finite high block through degree ``K`` and only
    applies the diffusion tail bound above ``K``.  The requirement
    ``K>=F+J`` ensures that the exact low/high coupling has finite harmonic
    support.  A second extension through ``K+F`` captures the complete
    finite-high/tail coupling.

    Gershgorin and induced matrix-norm bounds are used instead of fitted
    eigenvalues.  The unknown source tail and the operator ball are then added
    in norm exactly as in ``evaluate_chapter6_wlc_high_resolvent_bound``.
    """

    if not isinstance(
        source_isolation,
        Chapter6ProjectedGeneratorIsolation,
    ):
        raise TypeError(
            "source_isolation must be a Chapter6ProjectedGeneratorIsolation"
        )
    if not source_isolation.closed:
        raise ValueError("source_isolation must be closed")
    if not source_isolation.conditional_gap_positive:
        raise ValueError(
            "source_isolation must have a positive conditional gap"
        )
    source_degree = int(source_isolation.maximum_degree)
    low = _even_degree(low_maximum_degree, "low_maximum_degree")
    if low >= source_degree:
        raise ValueError(
            "low_maximum_degree must be below the source cutoff"
        )
    split = _even_degree(tail_split_degree, "tail_split_degree")
    if split < source_degree + low:
        raise ValueError(
            "tail_split_degree must cover source plus low harmonic support"
        )
    field = np.asarray(field_coefficients, dtype=float)
    if (
        field.shape != (source_degree // 2,)
        or np.any(~np.isfinite(field))
    ):
        raise ValueError(
            "field_coefficients must match the source cutoff"
        )
    fraction = _contour_fraction(contour_fraction)
    ball_radius = _nonnegative_real(
        operator_ball_radius,
        "operator_ball_radius",
    )

    extended_degree = split + source_degree
    extended_field = np.zeros(extended_degree // 2)
    extended_field[: len(field)] = field
    _, generator = _axisymmetric_generator(
        extended_degree,
        extended_field,
        source_isolation.persistence_length,
    )
    low_dimension = low // 2 + 1
    split_dimension = split // 2 + 1
    finite_high = generator[
        low_dimension:split_dimension,
        low_dimension:split_dimension,
    ]
    finite_upper = _gershgorin_spectral_upper(finite_high)
    tail_cross = generator[
        split_dimension:,
        low_dimension:split_dimension,
    ]
    tail_cross_norm = _induced_two_norm_upper(tail_cross)
    next_tail_degree = split + 2
    tail_upper = float(
        -next_tail_degree
        * (next_tail_degree + 1.0)
        / (2.0 * source_isolation.persistence_length)
        + source_isolation.projected_field_linf_bound
    )
    high_upper_base = float(
        0.5
        * (
            finite_upper
            + tail_upper
            + math.sqrt(
                (finite_upper - tail_upper) ** 2
                + 4.0 * tail_cross_norm**2
            )
        )
    )
    low_high_cross = generator[low_dimension:, :low_dimension]
    low_high_cross_norm = _induced_two_norm_upper(low_high_cross)

    source_gap = float(
        source_isolation.conditional_exact_gap_lower_bound
    )
    uniform_gap = float(source_gap - 2.0 * ball_radius)
    if uniform_gap <= 0.0:
        raise ValueError("operator ball exhausts the conditional spectral gap")
    radius = float(fraction * uniform_gap)
    spectral_distance = float(min(radius, uniform_gap - radius))
    if spectral_distance <= 0.0:
        raise ValueError("Riesz contour must remain inside the exact gap")
    uncertainty = float(source_isolation.total_potential_uncertainty)
    principal_lower = float(
        source_isolation.projected_top_eigenvalue
        - uncertainty
        - ball_radius
    )
    high_upper = float(high_upper_base + uncertainty + ball_radius)
    high_margin = float(principal_lower - radius - high_upper)
    if not math.isfinite(high_margin) or high_margin <= 0.0:
        raise ValueError("the nested high-block margin must be positive")
    coupling = float(low_high_cross_norm + uncertainty + ball_radius)
    full_resolvent = float(1.0 / spectral_distance)
    bare_high_resolvent = float(1.0 / high_margin)
    high_row_resolvent = float(
        bare_high_resolvent * (1.0 + coupling * full_resolvent)
    )
    high_projector_row = float(radius * high_row_resolvent)
    diffusion_floor = float(
        (low + 2)
        * (low + 3.0)
        / (2.0 * source_isolation.persistence_length)
    )
    field_upper = float(source_isolation.projected_field_linf_bound)
    allowance = _outward_rounding_allowance(generator)
    diffusion_dominated = bool(
        split >= source_degree + low
        and high_upper_base
        <= -diffusion_floor + field_upper + allowance
    )
    ball_enclosed = bool(
        uniform_gap > 0.0
        and math.isclose(
            uniform_gap,
            source_gap - 2.0 * ball_radius,
            rel_tol=5e-15,
            abs_tol=5e-15,
        )
    )
    high_closed = bool(
        source_isolation.source_tail.closed
        and diffusion_dominated
        and ball_enclosed
        and uniform_gap > radius > 0.0
        and high_margin > 0.0
        and coupling >= uncertainty >= 0.0
        and high_row_resolvent >= bare_high_resolvent
        and high_projector_row == radius * high_row_resolvent
    )
    status = (
        "chapter6_wlc_high_resolvent_conditional"
        if high_closed
        else "chapter6_wlc_high_resolvent_not_closed"
    )
    return Chapter6WLCHighResolventBound(
        maximum_degree=low,
        next_even_degree=low + 2,
        persistence_length=float(source_isolation.persistence_length),
        diffusion_floor=diffusion_floor,
        exact_gap_lower=source_gap,
        operator_ball_radius=ball_radius,
        uniform_gap_lower=uniform_gap,
        contour_fraction=fraction,
        contour_radius=radius,
        principal_eigenvalue_lower=principal_lower,
        high_block_spectral_upper=high_upper,
        high_block_margin_lower=high_margin,
        low_high_coupling_norm_upper=coupling,
        full_resolvent_norm_upper=full_resolvent,
        bare_high_resolvent_norm_upper=bare_high_resolvent,
        high_row_resolvent_norm_upper=high_row_resolvent,
        high_projector_row_norm_upper=high_projector_row,
        diffusion_dominated=diffusion_dominated,
        operator_ball_enclosed=ball_enclosed,
        high_block_resolvent_closed=high_closed,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=status,
    )

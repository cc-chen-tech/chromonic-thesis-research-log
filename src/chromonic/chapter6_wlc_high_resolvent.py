"""Diffusion-weighted high-sector resolvent bounds for the Chapter 6 WLC."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from chromonic.chapter6_wlc_source_tail import (
    Chapter6ProjectedGeneratorIsolation,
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

"""Orthogonal ledgers for the Chapter 6 one-high angular sector."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real


@dataclass(frozen=True)
class Chapter6WLCFiniteHighProjectionSector:
    """Signed finite-projection bounds summed over orthogonal high degrees."""

    high_degree_minimum: int
    high_degree_maximum: int
    high_degree_count: int
    finite_projection_sector_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    every_mode_enclosed: bool
    finite_projection_sector_budget_positive: bool
    finite_projection_sector_certified: bool
    projection_exterior_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_degree_count > 0
            and self.high_degree_minimum >= 10
            and self.high_degree_maximum <= 240
            and self.finite_projection_sector_frobenius_upper
            < self.mixed_fourth_target
            and self.every_mode_enclosed
            and self.finite_projection_sector_budget_positive
            and self.finite_projection_sector_certified
            and not self.projection_exterior_enclosed
            and not self.full_p2468_ball_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_finite_high_projection_sector_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def evaluate_chapter6_finite_high_projection_sector(
    *,
    high_degrees: object,
    embedded_fourth_frobenius_uppers: object,
    every_mode_enclosed: bool,
    mixed_fourth_target: float,
) -> Chapter6WLCFiniteHighProjectionSector:
    """Sum one-high tensor norms in quadrature across distinct harmonics."""

    try:
        raw_degrees = tuple(high_degrees)  # type: ignore[arg-type]
        raw_uppers = tuple(
            embedded_fourth_frobenius_uppers  # type: ignore[arg-type]
        )
    except TypeError as error:
        raise TypeError("high degrees and bounds must be sequences") from error
    if not raw_degrees or len(raw_degrees) != len(raw_uppers):
        raise ValueError("high degrees and bounds must have one nonempty shape")
    degrees = []
    for value in raw_degrees:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("each high degree must be an even integer")
        degree = int(value)
        if degree < 10 or degree > 240 or degree % 2:
            raise ValueError("each high degree must be even and between 10 and 240")
        degrees.append(degree)
    if tuple(sorted(set(degrees))) != tuple(degrees):
        raise ValueError("high degrees must be strictly increasing")
    uppers = tuple(
        _positive_real(value, f"embedded_fourth_frobenius_uppers[{index}]")
        for index, value in enumerate(raw_uppers)
    )
    if not isinstance(every_mode_enclosed, bool):
        raise TypeError("every_mode_enclosed must be boolean")
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")

    squared = math.fsum(value * value for value in uppers)
    sector = math.nextafter(math.sqrt(squared), math.inf)
    positive = bool(sector < target)
    certified = bool(every_mode_enclosed and positive)
    return Chapter6WLCFiniteHighProjectionSector(
        high_degree_minimum=degrees[0],
        high_degree_maximum=degrees[-1],
        high_degree_count=len(degrees),
        finite_projection_sector_frobenius_upper=sector,
        mixed_fourth_target=target,
        target_margin_factor=float(target / sector),
        every_mode_enclosed=every_mode_enclosed,
        finite_projection_sector_budget_positive=positive,
        finite_projection_sector_certified=certified,
        projection_exterior_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_finite_high_projection_sector_closed"
            if certified
            else "chapter6_wlc_finite_high_projection_sector_open"
        ),
    )

"""Summable one-high exterior envelopes from the Onsager inverse-cube tail."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

from chromonic.chapter6_interaction_tail import (
    Chapter6OnsagerWeightedTailBound,
    chapter6_onsager_weighted_tail_bound,
)


@dataclass(frozen=True)
class Chapter6HighDegreeExteriorEnvelope:
    """Orthogonal high-degree exterior sector controlled by one marker norm."""

    normalized_exterior_frobenius_constant: float
    molecular_density: float
    angular_excluded_scale: float
    minimum_high_degree: int
    terminal_degree: int
    onsager_weighted_tail: Chapter6OnsagerWeightedTailBound
    high_generator_square_sum_upper: float
    exterior_sector_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    normalized_marker_enclosed: bool
    onsager_square_tail_enclosed: bool
    exterior_sector_budget_positive: bool
    exterior_sector_certified: bool
    finite_l120_sector_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.normalized_marker_enclosed
            and self.onsager_square_tail_enclosed
            and self.exterior_sector_budget_positive
            and self.exterior_sector_certified
            and self.exterior_sector_frobenius_upper
            < self.mixed_fourth_target
            and not self.finite_l120_sector_enclosed
            and not self.full_p2468_ball_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_high_degree_exterior_envelope_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _minimum_even_degree(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("minimum_high_degree must be an even integer")
    degree = int(value)
    if degree < 4 or degree % 2:
        raise ValueError("minimum_high_degree must be an even integer at least 4")
    return degree


def evaluate_chapter6_high_degree_exterior_envelope(
    *,
    normalized_exterior_frobenius_constant: float,
    molecular_density: float,
    angular_excluded_scale: float,
    minimum_high_degree: int,
    mixed_fourth_target: float,
    normalized_marker_enclosed: bool,
    terminal_degree: int = 4096,
) -> Chapter6HighDegreeExteriorEnvelope:
    """Apply one positive marker constant to the orthogonal Onsager tail.

    The whitened high multiplication direction at degree ``l`` has squared
    norm at most

    ``2 d M (2l+1) (-kappa_l)``.

    The one-high response is positive homogeneous in that direction.  Hence
    one normalized marker bound multiplies the square root of the summed
    Onsager weights.
    """

    constant = _positive_real(
        normalized_exterior_frobenius_constant,
        "normalized_exterior_frobenius_constant",
    )
    density = _positive_real(molecular_density, "molecular_density")
    excluded = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    minimum = _minimum_even_degree(minimum_high_degree)
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")
    if not isinstance(normalized_marker_enclosed, bool):
        raise TypeError("normalized_marker_enclosed must be boolean")
    tail = chapter6_onsager_weighted_tail_bound(
        minimum - 2,
        terminal_degree=terminal_degree,
    )
    prefactor = math.nextafter(2.0 * excluded * density, math.inf)
    square_sum = math.nextafter(
        prefactor * tail.recurrence_tail_upper_bound,
        math.inf,
    )
    exterior = math.nextafter(
        constant * math.sqrt(square_sum),
        math.inf,
    )
    budget = bool(exterior < target)
    certified = bool(
        normalized_marker_enclosed
        and tail.closed
        and budget
    )
    return Chapter6HighDegreeExteriorEnvelope(
        normalized_exterior_frobenius_constant=constant,
        molecular_density=density,
        angular_excluded_scale=excluded,
        minimum_high_degree=minimum,
        terminal_degree=int(terminal_degree),
        onsager_weighted_tail=tail,
        high_generator_square_sum_upper=square_sum,
        exterior_sector_frobenius_upper=exterior,
        mixed_fourth_target=target,
        target_margin_factor=float(target / exterior),
        normalized_marker_enclosed=normalized_marker_enclosed,
        onsager_square_tail_enclosed=tail.closed,
        exterior_sector_budget_positive=budget,
        exterior_sector_certified=certified,
        finite_l120_sector_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_high_degree_exterior_envelope_closed"
            if certified
            else "chapter6_high_degree_exterior_envelope_open"
        ),
    )

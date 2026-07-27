"""Combined finite and projection-exterior high-mode response budget."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real


@dataclass(frozen=True)
class Chapter6WLCP10CombinedBudget:
    """One source-adjacent high-mode tensor plus its conditional angular tail."""

    high_degree: int
    finite_projection_frobenius_upper: float
    projection_exterior_frobenius_upper: float
    combined_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    finite_projection_enclosed: bool
    conditional_stationary_source_angular_tail_enclosed: bool
    structured_source_tail_coupling_enclosed: bool
    source_adjacent_p2468_box_enclosed: bool
    projection_exterior_matches_finite_projection: bool
    combined_source_adjacent_budget_certified: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.finite_projection_enclosed
            and self.conditional_stationary_source_angular_tail_enclosed
            and self.structured_source_tail_coupling_enclosed
            and self.source_adjacent_p2468_box_enclosed
            and self.projection_exterior_matches_finite_projection
            and self.combined_source_adjacent_budget_certified
            and self.combined_frobenius_upper < self.mixed_fourth_target
            and not self.full_p2468_ball_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == (
                f"chapter6_wlc_p{self.high_degree}_combined_"
                "source_adjacent_budget_closed"
            )
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def evaluate_chapter6_wlc_p10_combined_budget(
    *,
    high_degree: int = 10,
    finite_projection_frobenius_upper: float,
    projection_exterior_frobenius_upper: float,
    mixed_fourth_target: float,
    finite_projection_enclosed: bool,
    conditional_stationary_source_angular_tail_enclosed: bool,
    structured_source_tail_coupling_enclosed: bool,
    source_adjacent_p2468_box_enclosed: bool,
    projection_exterior_matches_finite_projection: bool,
) -> Chapter6WLCP10CombinedBudget:
    """Add two outward Frobenius bounds and retain the exact claim boundary."""

    if isinstance(high_degree, bool) or not isinstance(high_degree, Integral):
        raise TypeError("high_degree must be an even integer")
    degree = int(high_degree)
    if degree < 10 or degree > 240 or degree % 2:
        raise ValueError(
            "high_degree must be even and lie between 10 and 240"
        )
    finite = _positive_real(
        finite_projection_frobenius_upper,
        "finite_projection_frobenius_upper",
    )
    exterior = _positive_real(
        projection_exterior_frobenius_upper,
        "projection_exterior_frobenius_upper",
    )
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")
    for value, name in (
        (finite_projection_enclosed, "finite_projection_enclosed"),
        (
            conditional_stationary_source_angular_tail_enclosed,
            "conditional_stationary_source_angular_tail_enclosed",
        ),
        (
            structured_source_tail_coupling_enclosed,
            "structured_source_tail_coupling_enclosed",
        ),
        (
            source_adjacent_p2468_box_enclosed,
            "source_adjacent_p2468_box_enclosed",
        ),
        (
            projection_exterior_matches_finite_projection,
            "projection_exterior_matches_finite_projection",
        ),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")
    combined = math.nextafter(math.fsum((finite, exterior)), math.inf)
    certified = bool(
        finite_projection_enclosed
        and conditional_stationary_source_angular_tail_enclosed
        and structured_source_tail_coupling_enclosed
        and source_adjacent_p2468_box_enclosed
        and projection_exterior_matches_finite_projection
        and combined < target
    )
    return Chapter6WLCP10CombinedBudget(
        high_degree=degree,
        finite_projection_frobenius_upper=finite,
        projection_exterior_frobenius_upper=exterior,
        combined_frobenius_upper=combined,
        mixed_fourth_target=target,
        target_margin_factor=float(target / combined),
        finite_projection_enclosed=finite_projection_enclosed,
        conditional_stationary_source_angular_tail_enclosed=(
            conditional_stationary_source_angular_tail_enclosed
        ),
        structured_source_tail_coupling_enclosed=(
            structured_source_tail_coupling_enclosed
        ),
        source_adjacent_p2468_box_enclosed=(
            source_adjacent_p2468_box_enclosed
        ),
        projection_exterior_matches_finite_projection=(
            projection_exterior_matches_finite_projection
        ),
        combined_source_adjacent_budget_certified=certified,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            f"chapter6_wlc_p{degree}_combined_source_adjacent_budget_closed"
            if certified
            else f"chapter6_wlc_p{degree}_combined_source_adjacent_budget_open"
        ),
    )

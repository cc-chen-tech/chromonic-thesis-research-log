"""Minkowski closure of finite and exterior one-high degree sectors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real


@dataclass(frozen=True)
class Chapter6CompleteHighDegreeSector:
    minimum_high_degree: int
    finite_l120_frobenius_upper: float
    exterior_frobenius_upper: float
    complete_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    finite_l120_sector_enclosed: bool
    finite_l120_tail_vanishes: bool
    exterior_sector_enclosed: bool
    minkowski_combination_enclosed: bool
    complete_sector_budget_positive: bool
    complete_sector_certified: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.finite_l120_sector_enclosed
            and self.finite_l120_tail_vanishes
            and self.exterior_sector_enclosed
            and self.minkowski_combination_enclosed
            and self.complete_sector_budget_positive
            and self.complete_sector_certified
            and self.complete_frobenius_upper < self.mixed_fourth_target
            and not self.full_p2468_ball_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_complete_high_degree_sector_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def evaluate_chapter6_complete_high_degree_sector(
    *,
    minimum_high_degree: int,
    finite_l120_frobenius_upper: float,
    exterior_frobenius_upper: float,
    mixed_fourth_target: float,
    finite_l120_sector_enclosed: bool,
    finite_l120_tail_vanishes: bool,
    exterior_sector_enclosed: bool,
) -> Chapter6CompleteHighDegreeSector:
    """Add orthogonal finite and exterior sector norms by Minkowski."""

    if (
        isinstance(minimum_high_degree, bool)
        or not isinstance(minimum_high_degree, Integral)
    ):
        raise TypeError("minimum_high_degree must be an even integer")
    minimum = int(minimum_high_degree)
    if minimum < 4 or minimum % 2:
        raise ValueError("minimum_high_degree must be an even integer at least 4")
    finite = _positive_real(
        finite_l120_frobenius_upper,
        "finite_l120_frobenius_upper",
    )
    exterior = _positive_real(
        exterior_frobenius_upper,
        "exterior_frobenius_upper",
    )
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")
    for value, name in (
        (finite_l120_sector_enclosed, "finite_l120_sector_enclosed"),
        (finite_l120_tail_vanishes, "finite_l120_tail_vanishes"),
        (exterior_sector_enclosed, "exterior_sector_enclosed"),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")
    complete = math.nextafter(math.fsum((finite, exterior)), math.inf)
    budget = bool(complete < target)
    certified = bool(
        finite_l120_sector_enclosed
        and finite_l120_tail_vanishes
        and exterior_sector_enclosed
        and budget
    )
    return Chapter6CompleteHighDegreeSector(
        minimum_high_degree=minimum,
        finite_l120_frobenius_upper=finite,
        exterior_frobenius_upper=exterior,
        complete_frobenius_upper=complete,
        mixed_fourth_target=target,
        target_margin_factor=float(target / complete),
        finite_l120_sector_enclosed=finite_l120_sector_enclosed,
        finite_l120_tail_vanishes=finite_l120_tail_vanishes,
        exterior_sector_enclosed=exterior_sector_enclosed,
        minkowski_combination_enclosed=True,
        complete_sector_budget_positive=budget,
        complete_sector_certified=certified,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_complete_high_degree_sector_closed"
            if certified
            else "chapter6_complete_high_degree_sector_open"
        ),
    )

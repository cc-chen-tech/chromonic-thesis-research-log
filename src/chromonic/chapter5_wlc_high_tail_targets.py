"""Exact target reduction for Chapter 5 high-angular response sectors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_interaction_tail import (
    Chapter6OnsagerWeightedTailBound,
    chapter6_onsager_weighted_tail_bound,
)


@dataclass(frozen=True)
class Chapter5WLCHighMultiplicityTarget:
    """Maximum normalized response constant allowed for one high multiplicity."""

    high_multiplicity: int
    symmetric_slot_count: int
    normalized_sector_factor_upper: float
    maximum_normalized_response_constant: float


@dataclass(frozen=True)
class Chapter5WLCHighTailTargets:
    """Source-specific targets; this object does not certify the responses."""

    molecular_density: float
    minimum_high_degree: int
    low_variation_coefficient_budget: float
    onsager_weighted_tail: Chapter6OnsagerWeightedTailBound
    high_generator_square_sum_upper: float
    targets: tuple[
        Chapter5WLCHighMultiplicityTarget,
        Chapter5WLCHighMultiplicityTarget,
        Chapter5WLCHighMultiplicityTarget,
        Chapter5WLCHighMultiplicityTarget,
    ]
    exact_slot_reduction_closed: bool
    onsager_high_square_tail_enclosed: bool
    one_high_sector_certified: bool
    multihigh_sectors_certified: bool
    finite_low_ball_certified: bool
    continuum_source_enclosed: bool
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCFactorizedHighSector:
    """One infinite high-multiplicity sector after an enclosed comparison."""

    target: Chapter5WLCHighMultiplicityTarget
    normalized_fixed_slot_response_constant: float
    sector_frobenius_upper: float
    target_margin_factor: float
    normalized_comparison_enclosed: bool
    sector_budget_positive: bool
    factorized_high_sector_certified: bool
    finite_low_ball_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.normalized_comparison_enclosed
            and self.sector_budget_positive
            and self.factorized_high_sector_certified
            and self.sector_frobenius_upper
            < (
                self.target.normalized_sector_factor_upper
                * self.target.maximum_normalized_response_constant
            )
            and not self.finite_low_ball_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter5_wlc_factorized_high_sector_closed"
        )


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


def _minimum_high_degree(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError("minimum_high_degree must be an even integer at least 4")
    degree = int(value)
    if degree < 4 or degree % 2:
        raise ValueError("minimum_high_degree must be an even integer at least 4")
    return degree


def _high_multiplicity(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError("high_multiplicity must be an integer from one to four")
    multiplicity = int(value)
    if multiplicity not in (1, 2, 3, 4):
        raise ValueError("high_multiplicity must be an integer from one to four")
    return multiplicity


def _outward_sector_factor(square_sum: float, multiplicity: int) -> float:
    if multiplicity == 1:
        power = math.nextafter(math.sqrt(square_sum), math.inf)
    elif multiplicity == 2:
        power = square_sum
    elif multiplicity == 3:
        root = math.nextafter(math.sqrt(square_sum), math.inf)
        power = math.nextafter(square_sum * root, math.inf)
    else:
        power = math.nextafter(square_sum * square_sum, math.inf)
    slots = math.nextafter(math.sqrt(math.comb(4, multiplicity)), math.inf)
    return math.nextafter(slots * power, math.inf)


def evaluate_chapter5_wlc_high_tail_targets(
    *,
    molecular_density: float,
    minimum_high_degree: int,
    low_variation_coefficient_budget: float,
    terminal_degree: int = 4096,
) -> Chapter5WLCHighTailTargets:
    """Reduce every P12-and-higher sector to four scalar proof targets.

    For a normalized interaction-energy high coordinate at degree ``l``, the
    multiplication-generator norm squared is bounded by

    ``2 rho (2l+1) (-kappa_l)``.

    Orthogonality and the four symmetric tensor slots then give

    ``||T_k||_F <= sqrt(C(4,k)) C_k Q^(k/2)``.

    The returned constants are therefore necessary per-sector ceilings for a
    future response comparison.  No response comparison is asserted here.
    """

    density = _positive_real(molecular_density, "molecular_density")
    minimum = _minimum_high_degree(minimum_high_degree)
    budget = _positive_real(
        low_variation_coefficient_budget,
        "low_variation_coefficient_budget",
    )
    tail = chapter6_onsager_weighted_tail_bound(
        minimum - 2,
        terminal_degree=terminal_degree,
    )
    square_sum = math.nextafter(
        math.nextafter(2.0 * density, math.inf) * tail.recurrence_tail_upper_bound,
        math.inf,
    )
    targets = []
    for multiplicity in range(1, 5):
        factor = _outward_sector_factor(square_sum, multiplicity)
        maximum = math.nextafter(budget / factor, 0.0)
        targets.append(
            Chapter5WLCHighMultiplicityTarget(
                high_multiplicity=multiplicity,
                symmetric_slot_count=math.comb(4, multiplicity),
                normalized_sector_factor_upper=factor,
                maximum_normalized_response_constant=maximum,
            )
        )
    closed = bool(
        tail.closed
        and square_sum > 0.0
        and all(
            row.normalized_sector_factor_upper > 0.0
            and row.maximum_normalized_response_constant > 0.0
            for row in targets
        )
    )
    return Chapter5WLCHighTailTargets(
        molecular_density=density,
        minimum_high_degree=minimum,
        low_variation_coefficient_budget=budget,
        onsager_weighted_tail=tail,
        high_generator_square_sum_upper=square_sum,
        targets=tuple(targets),  # type: ignore[arg-type]
        exact_slot_reduction_closed=closed,
        onsager_high_square_tail_enclosed=tail.closed,
        one_high_sector_certified=False,
        multihigh_sectors_certified=False,
        finite_low_ball_certified=False,
        continuum_source_enclosed=False,
        closed=closed,
        status=(
            "chapter5_wlc_high_tail_targets_closed"
            if closed
            else "chapter5_wlc_high_tail_targets_open"
        ),
    )


def evaluate_chapter5_wlc_factorized_high_sector(
    *,
    molecular_density: float,
    minimum_high_degree: int,
    low_variation_coefficient_budget: float,
    high_multiplicity: int,
    normalized_fixed_slot_response_constant: float,
    normalized_comparison_enclosed: bool,
    terminal_degree: int = 4096,
) -> Chapter5WLCFactorizedHighSector:
    """Consume a uniform response comparison without promoting weaker data.

    If an independently enclosed fixed-slot estimate has the form

    ``||T(h_l1,...,h_lk,.,...)|| <= C_k product_j h_lj``,

    the exact orthogonal high-degree reduction bounds the complete sector by
    ``sqrt(binomial(4,k)) C_k Q^(k/2)``.  A single-degree or source-center
    calculation must pass ``normalized_comparison_enclosed=False`` and
    therefore cannot close this certificate.
    """

    multiplicity = _high_multiplicity(high_multiplicity)
    constant = _positive_real(
        normalized_fixed_slot_response_constant,
        "normalized_fixed_slot_response_constant",
    )
    if not isinstance(normalized_comparison_enclosed, bool):
        raise TypeError("normalized_comparison_enclosed must be boolean")
    targets = evaluate_chapter5_wlc_high_tail_targets(
        molecular_density=molecular_density,
        minimum_high_degree=minimum_high_degree,
        low_variation_coefficient_budget=low_variation_coefficient_budget,
        terminal_degree=terminal_degree,
    )
    target = targets.targets[multiplicity - 1]
    sector = math.nextafter(
        target.normalized_sector_factor_upper * constant,
        math.inf,
    )
    budget = bool(
        sector
        < (
            target.normalized_sector_factor_upper
            * target.maximum_normalized_response_constant
        )
    )
    certified = bool(targets.closed and normalized_comparison_enclosed and budget)
    return Chapter5WLCFactorizedHighSector(
        target=target,
        normalized_fixed_slot_response_constant=constant,
        sector_frobenius_upper=sector,
        target_margin_factor=float(low_variation_coefficient_budget / sector),
        normalized_comparison_enclosed=normalized_comparison_enclosed,
        sector_budget_positive=budget,
        factorized_high_sector_certified=certified,
        finite_low_ball_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_factorized_high_sector_closed"
            if certified
            else "chapter5_wlc_factorized_high_sector_open"
        ),
    )

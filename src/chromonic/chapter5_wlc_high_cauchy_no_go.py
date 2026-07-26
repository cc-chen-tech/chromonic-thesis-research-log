"""Analytic no-go test for a coarse Chapter 5 high-mode proof route.

This module excludes only the dimension-free Cauchy-polydisk transverse
semigroup estimate used by the inherited Chapter 6 reduction.  It does not
exclude a sharper WLC smoothing argument or make a physical stability claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
import math
from numbers import Real


@dataclass(frozen=True)
class Chapter5WLCDimensionFreeCauchyNoGo:
    """Lower bound on the best possible fourth-order Cauchy route."""

    activity_prefactor: float
    molecular_density: float
    reduced_multiplier_lower: float
    high_interaction_embedding: float
    full_interaction_embedding: float
    maximum_admissible_angular_gap: float
    fourth_response_budget: float
    admissible_analytic_fraction_upper: float
    cauchy_factor_lower: float
    optimistic_transverse_decay_upper: float
    optimistic_geometric_ratio_lower: float
    optimistic_zeroth_moment_lower: float
    transverse_fourth_lower: float
    minimum_budget_excess: float
    analytic_minimization_closed: bool
    optimistic_decay_reduction_closed: bool
    proof_route_excluded: bool
    high_sector_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.analytic_minimization_closed
            and self.optimistic_decay_reduction_closed
            and self.proof_route_excluded
            and self.transverse_fourth_lower > self.fourth_response_budget
            and self.minimum_budget_excess > 0.0
            and not self.high_sector_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_dimension_free_cauchy_route_excluded"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _fraction_lower(value: Fraction) -> float:
    rounded = float(value)
    if Fraction.from_float(rounded) > value:
        rounded = math.nextafter(rounded, -math.inf)
    return rounded


def _decimal_lower(value: Decimal) -> float:
    rounded = float(value)
    if Decimal.from_float(rounded) > value:
        rounded = math.nextafter(rounded, -math.inf)
    return rounded


def evaluate_chapter5_wlc_dimension_free_cauchy_no_go(
    *,
    activity_prefactor: float,
    molecular_density: float,
    reduced_multiplier_lower: float,
    high_interaction_embedding: float,
    full_interaction_embedding: float,
    maximum_admissible_angular_gap: float,
    fourth_response_budget: float,
) -> Chapter5WLCDimensionFreeCauchyNoGo:
    """Exclude the entire admissible Cauchy-radius family when possible.

    The inherited dimension-free estimate uses, for ``0 < a < 1/4``,

    ``(1-2a)^(-1) [4/(a Delta)]^4 h_H h^3``.

    The scalar factor ``1/[a^4(1-2a)]`` decreases on this interval and has
    infimum 512 at its open right endpoint.  Its transverse decay rate is
    strictly below ``Delta``.  The ball contains the source, so no uniform
    spectral-gap lower bound can exceed the supplied source-gap upper
    ceiling.  Using that ceiling as both the denominator gap and decay rate
    is therefore optimistic and only decreases the geometric length sum.
    Consequently the returned number is a lower bound for the current
    embedding-plus-Cauchy architecture before its other nonnegative
    fixed-mass product-rule terms are added.
    """

    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    reduced = _positive_real(
        reduced_multiplier_lower,
        "reduced_multiplier_lower",
    )
    high = _positive_real(
        high_interaction_embedding,
        "high_interaction_embedding",
    )
    full = _positive_real(
        full_interaction_embedding,
        "full_interaction_embedding",
    )
    gap = _positive_real(
        maximum_admissible_angular_gap,
        "maximum_admissible_angular_gap",
    )
    budget = _positive_real(fourth_response_budget, "fourth_response_budget")
    if high > full:
        raise ValueError(
            "full_interaction_embedding must dominate the high embedding"
        )

    cauchy_factor = 512.0
    prefactor_exact = (
        Fraction.from_float(activity)
        * 512
        * 4**4
        * Fraction.from_float(high)
        * Fraction.from_float(full) ** 3
        / Fraction.from_float(density)
        / Fraction.from_float(gap) ** 4
    )
    prefactor_lower = _fraction_lower(prefactor_exact)
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        exponent = -(
            Decimal.from_float(reduced) + Decimal.from_float(gap)
        )
        ratio_decimal = exponent.exp()
        moment_decimal = ratio_decimal / (Decimal(1) - ratio_decimal)
    ratio_lower = _decimal_lower(ratio_decimal)
    moment_lower = _decimal_lower(moment_decimal)
    transverse_exact_lower = (
        Fraction.from_float(prefactor_lower)
        * Fraction.from_float(moment_lower)
    )
    transverse_lower = _fraction_lower(transverse_exact_lower)
    excess = _fraction_lower(
        Fraction.from_float(transverse_lower)
        - Fraction.from_float(budget)
    )
    excluded = bool(transverse_lower > budget and excess > 0.0)
    return Chapter5WLCDimensionFreeCauchyNoGo(
        activity_prefactor=activity,
        molecular_density=density,
        reduced_multiplier_lower=reduced,
        high_interaction_embedding=high,
        full_interaction_embedding=full,
        maximum_admissible_angular_gap=gap,
        fourth_response_budget=budget,
        admissible_analytic_fraction_upper=0.25,
        cauchy_factor_lower=cauchy_factor,
        optimistic_transverse_decay_upper=gap,
        optimistic_geometric_ratio_lower=ratio_lower,
        optimistic_zeroth_moment_lower=moment_lower,
        transverse_fourth_lower=transverse_lower,
        minimum_budget_excess=excess,
        analytic_minimization_closed=True,
        optimistic_decay_reduction_closed=True,
        proof_route_excluded=excluded,
        high_sector_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_dimension_free_cauchy_route_excluded"
            if excluded
            else "chapter5_wlc_dimension_free_cauchy_route_not_excluded"
        ),
    )

"""No-go certificate for normalized multihigh Cauchy estimates.

This module excludes the generic dimension-free fourth-endpoint Cauchy
architecture for sectors with two, three, or four high harmonic arguments.
It does not exclude correlated or degree-resolved WLC response estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Integral

from chromonic.chapter5_wlc_full_cauchy_no_go import (
    _decimal,
    _decimal_lower,
    _gamma_upper,
    _geometric_moment_lowers,
    _positive_decay_numerator,
    _positive_real,
)


@dataclass(frozen=True)
class Chapter5WLCMultiHighCauchyNoGo:
    """Uniform lower bound on one normalized multihigh proof route."""

    high_multiplicity: int
    activity_prefactor: float
    molecular_density: float
    reduced_multiplier_lower: float
    full_interaction_embedding: float
    uniform_spectral_gap_lower: float
    maximum_normalized_response_constant: float
    partition_count: int
    analytic_fraction_cover_upper: float
    minimizing_interval_lower: float
    minimizing_interval_upper: float
    normalized_fourth_uniform_lower: float
    minimum_target_ratio: float
    minimum_target_excess: float
    positive_decay_domain_covered: bool
    interval_monotonicity_closed: bool
    directed_rounding_closed: bool
    proof_route_excluded: bool
    multihigh_sector_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.positive_decay_domain_covered
            and self.interval_monotonicity_closed
            and self.directed_rounding_closed
            and self.proof_route_excluded
            and self.minimum_target_ratio > 1.0
            and self.minimum_target_excess > 0.0
            and not self.multihigh_sector_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_multihigh_cauchy_route_excluded"
        )


def _multiplicity(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("high_multiplicity must be an integer from two through four")
    multiplicity = int(value)
    if multiplicity not in (2, 3, 4):
        raise ValueError("high_multiplicity must be from two through four")
    return multiplicity


def _normalized_prefactor_lower(
    *,
    high_multiplicity: int,
    analytic_fraction_upper: Decimal,
    gap: Decimal,
    full_embedding: Decimal,
) -> Decimal:
    upper = analytic_fraction_upper
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        semigroup_denominator_upper = (
            Decimal(1) - Decimal(2) * upper
        )
        cauchy_denominator_upper = upper * gap
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        semigroup_lower = Decimal(1) / semigroup_denominator_upper
        cauchy_lower = (
            Decimal(4) / cauchy_denominator_upper
        ) ** 4
        return (
            semigroup_lower
            * cauchy_lower
            * full_embedding ** (4 - high_multiplicity)
        )


def evaluate_chapter5_wlc_multihigh_cauchy_no_go(
    *,
    high_multiplicity: int,
    activity_prefactor: float,
    molecular_density: float,
    reduced_multiplier_lower: float,
    full_interaction_embedding: float,
    uniform_spectral_gap_lower: float,
    maximum_normalized_response_constant: float,
    partition_count: int = 256,
    analytic_fraction_cover_upper: float = 0.216,
) -> Chapter5WLCMultiHighCauchyNoGo:
    """Exclude one normalized ``k``-high Cauchy comparison if possible.

    After division by the product of the ``k`` high-direction norms, the
    fourth endpoint contains only ``h_full^(4-k)``.  The same interval
    monotonicity used for the one-high certificate then applies.
    """

    multiplicity = _multiplicity(high_multiplicity)
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    reduced = _positive_real(
        reduced_multiplier_lower,
        "reduced_multiplier_lower",
    )
    full = _positive_real(
        full_interaction_embedding,
        "full_interaction_embedding",
    )
    gap = _positive_real(
        uniform_spectral_gap_lower,
        "uniform_spectral_gap_lower",
    )
    target = _positive_real(
        maximum_normalized_response_constant,
        "maximum_normalized_response_constant",
    )
    cover = _positive_real(
        analytic_fraction_cover_upper,
        "analytic_fraction_cover_upper",
    )
    if isinstance(partition_count, bool) or not isinstance(partition_count, int):
        raise TypeError("partition_count must be a positive integer")
    if partition_count <= 0:
        raise ValueError("partition_count must be a positive integer")
    if cover >= 0.25:
        raise ValueError("analytic_fraction_cover_upper must be below 0.25")
    if _positive_decay_numerator(cover) > 0:
        raise ValueError(
            "analytic_fraction_cover_upper must cover the positive-decay domain"
        )

    activity_decimal = _decimal(activity)
    density_decimal = _decimal(density)
    reduced_decimal = _decimal(reduced)
    full_decimal = _decimal(full)
    gap_decimal = _decimal(gap)
    target_decimal = _decimal(target)
    cover_decimal = _decimal(cover)
    count_decimal = Decimal(partition_count)
    minimum: Decimal | None = None
    minimum_index = -1
    for index in range(partition_count):
        lower = cover_decimal * Decimal(index) / count_decimal
        upper = cover_decimal * Decimal(index + 1) / count_decimal
        if _positive_decay_numerator(lower) <= 0:
            break
        gamma_upper = _gamma_upper(
            analytic_fraction_lower=lower,
            gap=gap_decimal,
        )
        with localcontext() as context:
            context.prec = 100
            context.rounding = ROUND_CEILING
            exponent_magnitude_upper = reduced_decimal + gamma_upper
        with localcontext() as context:
            context.prec = 100
            context.rounding = ROUND_FLOOR
            ratio_lower = (-exponent_magnitude_upper).exp()
        moment0 = _geometric_moment_lowers(ratio_lower)[0]
        prefactor = _normalized_prefactor_lower(
            high_multiplicity=multiplicity,
            analytic_fraction_upper=upper,
            gap=gap_decimal,
            full_embedding=full_decimal,
        )
        with localcontext() as context:
            context.prec = 100
            context.rounding = ROUND_FLOOR
            interval_lower = (
                activity_decimal * prefactor * moment0 / density_decimal
            )
        if minimum is None or interval_lower < minimum:
            minimum = interval_lower
            minimum_index = index
    if minimum is None or minimum_index < 0:
        raise ValueError("positive-decay partition must contain an interval")

    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        ratio_decimal = minimum / target_decimal
        excess_decimal = minimum - target_decimal
    lower_float = _decimal_lower(minimum)
    ratio_float = _decimal_lower(ratio_decimal)
    excess_float = _decimal_lower(excess_decimal)
    excluded = bool(ratio_float > 1.0 and excess_float > 0.0)
    return Chapter5WLCMultiHighCauchyNoGo(
        high_multiplicity=multiplicity,
        activity_prefactor=activity,
        molecular_density=density,
        reduced_multiplier_lower=reduced,
        full_interaction_embedding=full,
        uniform_spectral_gap_lower=gap,
        maximum_normalized_response_constant=target,
        partition_count=partition_count,
        analytic_fraction_cover_upper=cover,
        minimizing_interval_lower=float(
            cover_decimal * Decimal(minimum_index) / count_decimal
        ),
        minimizing_interval_upper=float(
            cover_decimal * Decimal(minimum_index + 1) / count_decimal
        ),
        normalized_fourth_uniform_lower=lower_float,
        minimum_target_ratio=ratio_float,
        minimum_target_excess=excess_float,
        positive_decay_domain_covered=True,
        interval_monotonicity_closed=True,
        directed_rounding_closed=True,
        proof_route_excluded=excluded,
        multihigh_sector_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_multihigh_cauchy_route_excluded"
            if excluded
            else "chapter5_wlc_multihigh_cauchy_route_not_excluded"
        ),
    )

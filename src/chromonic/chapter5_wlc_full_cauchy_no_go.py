"""Interval no-go certificate for the complete Chapter 5 Cauchy route.

The result concerns the current dimension-free transverse semigroup estimate
after the exact fixed-mass product rule is charged with supplied multiplier
derivative bounds.  It excludes that proof architecture, not the physical
high-mode sector and not a sharper WLC smoothing estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import math
from numbers import Real


@dataclass(frozen=True)
class Chapter5WLCFullCauchyNoGo:
    """Uniform lower certificate for the current absolute-bound evaluator."""

    activity_prefactor: float
    molecular_density: float
    reduced_multiplier_lower: float
    reduced_multiplier_derivative_bounds: tuple[float, float, float]
    high_interaction_embedding: float
    full_interaction_embedding: float
    uniform_spectral_gap_lower: float
    fourth_response_budget: float
    partition_count: int
    analytic_fraction_cover_upper: float
    minimizing_interval_lower: float
    minimizing_interval_upper: float
    transverse_fourth_uniform_lower: float
    minimum_budget_excess: float
    positive_decay_domain_covered: bool
    interval_monotonicity_closed: bool
    directed_rounding_closed: bool
    proof_route_excluded: bool
    high_sector_certified: bool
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
            and self.transverse_fourth_uniform_lower
            > self.fourth_response_budget
            and self.minimum_budget_excess > 0.0
            and not self.high_sector_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_complete_cauchy_route_excluded"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _nonnegative_tuple(
    values: object,
    *,
    length: int,
    name: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error
    if len(raw) != length:
        raise ValueError(f"{name} must contain exactly {length} values")
    result = []
    for index, value in enumerate(raw):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name}[{index}] must be nonnegative")
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError(f"{name}[{index}] must be nonnegative")
        result.append(scalar)
    return tuple(result)


def _decimal(value: float) -> Decimal:
    return Decimal.from_float(value)


def _decimal_lower(value: Decimal) -> float:
    rounded = float(value)
    if Decimal.from_float(rounded) > value:
        rounded = math.nextafter(rounded, -math.inf)
    return rounded


def _positive_decay_numerator(value: float | Decimal) -> Fraction:
    fraction = (
        Fraction.from_float(value)
        if isinstance(value, float)
        else Fraction(value)
    )
    return (
        Fraction(1)
        - 6 * fraction
        + 8 * fraction**2
        - 8 * fraction**3
    )


def _geometric_moment_lowers(ratio: Decimal) -> tuple[Decimal, ...]:
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        one_minus_upper = Decimal(1) - ratio
        denominator1 = one_minus_upper
        denominator2 = one_minus_upper**2
        denominator3 = one_minus_upper**3
        denominator4 = one_minus_upper**4
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        moment0 = ratio / denominator1
        moment1 = ratio / denominator2
        moment2 = ratio * (Decimal(1) + ratio) / denominator3
        moment3 = (
            ratio
            * (Decimal(1) + Decimal(4) * ratio + ratio**2)
            / denominator4
        )
    return moment0, moment1, moment2, moment3


def _gamma_upper(
    *,
    analytic_fraction_lower: Decimal,
    gap: Decimal,
) -> Decimal:
    lower = analytic_fraction_lower
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        eta_denominator_upper = (
            Decimal(1) - Decimal(2) * lower
        )
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        eta_lower = Decimal(2) * lower / eta_denominator_upper
        eta_squared_lower = eta_lower**2
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        decay_fraction_upper = (
            Decimal(1) - Decimal(2) * lower - eta_squared_lower
        )
        return gap * decay_fraction_upper


def _transverse_prefactor_lower(
    *,
    derivative_order: int,
    analytic_fraction_upper: Decimal,
    gap: Decimal,
    high_embedding: Decimal,
    full_embedding: Decimal,
) -> Decimal:
    order = Decimal(derivative_order)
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
        semigroup = Decimal(1) / semigroup_denominator_upper
        cauchy = (order / cauchy_denominator_upper) ** derivative_order
        return (
            semigroup
            * cauchy
            * high_embedding
            * full_embedding ** (derivative_order - 1)
        )


def evaluate_chapter5_wlc_full_cauchy_no_go(
    *,
    activity_prefactor: float,
    molecular_density: float,
    reduced_multiplier_lower: float,
    reduced_multiplier_derivative_bounds: object,
    high_interaction_embedding: float,
    full_interaction_embedding: float,
    uniform_spectral_gap_lower: float,
    fourth_response_budget: float,
    partition_count: int = 256,
    analytic_fraction_cover_upper: float = 0.216,
) -> Chapter5WLCFullCauchyNoGo:
    """Exclude every admissible analytic fraction for the supplied route.

    For ``0<a<1/4``, each transverse derivative prefactor

    ``(1-2a)^(-1) [k/(a Delta)]^k h_H h^(k-1)``

    decreases with ``a`` for ``k=1,...,4``.  The transverse decay rate
    decreases with ``a``, so every geometric length moment increases.  On
    each partition interval ``[a_i,a_(i+1)]`` the prefactor at the right
    endpoint times the moment at the left endpoint is therefore a lower
    bound.  Directed decimal rounding makes the finite partition reduction
    fail closed.
    """

    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    reduced = _positive_real(
        reduced_multiplier_lower,
        "reduced_multiplier_lower",
    )
    multiplier = _nonnegative_tuple(
        reduced_multiplier_derivative_bounds,
        length=3,
        name="reduced_multiplier_derivative_bounds",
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
        uniform_spectral_gap_lower,
        "uniform_spectral_gap_lower",
    )
    budget = _positive_real(fourth_response_budget, "fourth_response_budget")
    cover = _positive_real(
        analytic_fraction_cover_upper,
        "analytic_fraction_cover_upper",
    )
    if high > full:
        raise ValueError(
            "full_interaction_embedding must dominate the high embedding"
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
    multiplier_decimal = tuple(_decimal(value) for value in multiplier)
    high_decimal = _decimal(high)
    full_decimal = _decimal(full)
    gap_decimal = _decimal(gap)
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
        if not (Decimal(0) < ratio_lower < Decimal(1)):
            raise ValueError("directed geometric ratio must lie in (0,1)")
        moments = _geometric_moment_lowers(ratio_lower)
        prefactors = tuple(
            _transverse_prefactor_lower(
                derivative_order=order,
                analytic_fraction_upper=upper,
                gap=gap_decimal,
                high_embedding=high_decimal,
                full_embedding=full_decimal,
            )
            for order in range(1, 5)
        )
        mu1, mu2, mu3 = multiplier_decimal
        p1, p2, p3, p4 = prefactors
        m0, m1, m2, m3 = moments
        with localcontext() as context:
            context.prec = 100
            context.rounding = ROUND_FLOOR
            bracket = (
                p4 * m0
                + Decimal(3) * mu1 * p3 * m1
                + p2
                * (
                    Decimal(3) * mu1**2 * m2
                    + Decimal(3) * mu2 * m1
                )
                + p1
                * (
                    mu3 * m1
                    + Decimal(3) * mu1 * mu2 * m2
                    + mu1**3 * m3
                )
            )
            interval_lower = activity_decimal * bracket / density_decimal
        if minimum is None or interval_lower < minimum:
            minimum = interval_lower
            minimum_index = index

    if minimum is None or minimum_index < 0:
        raise ValueError("positive-decay partition must contain an interval")
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        excess_decimal = minimum - _decimal(budget)
    transverse_lower = _decimal_lower(minimum)
    excess = _decimal_lower(excess_decimal)
    interval_lower = float(
        cover_decimal * Decimal(minimum_index) / count_decimal
    )
    interval_upper = float(
        cover_decimal * Decimal(minimum_index + 1) / count_decimal
    )
    excluded = bool(transverse_lower > budget and excess > 0.0)
    return Chapter5WLCFullCauchyNoGo(
        activity_prefactor=activity,
        molecular_density=density,
        reduced_multiplier_lower=reduced,
        reduced_multiplier_derivative_bounds=multiplier,  # type: ignore[arg-type]
        high_interaction_embedding=high,
        full_interaction_embedding=full,
        uniform_spectral_gap_lower=gap,
        fourth_response_budget=budget,
        partition_count=partition_count,
        analytic_fraction_cover_upper=cover,
        minimizing_interval_lower=interval_lower,
        minimizing_interval_upper=interval_upper,
        transverse_fourth_uniform_lower=transverse_lower,
        minimum_budget_excess=excess,
        positive_decay_domain_covered=True,
        interval_monotonicity_closed=True,
        directed_rounding_closed=True,
        proof_route_excluded=excluded,
        high_sector_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_complete_cauchy_route_excluded"
            if excluded
            else "chapter5_wlc_complete_cauchy_route_not_excluded"
        ),
    )

"""Restricted P2468 Taylor-Schur response bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Real


@dataclass(frozen=True)
class Chapter6WLCP2468SliceResponseBound:
    """Uniform response on the zero-high-base P2468 slice."""

    center_low_response_bound: float
    center_cubic_frobenius_upper: float
    uniform_fourth_frobenius_upper: float
    working_energy_radius: float
    certified_p2468_energy_radius: float
    third_variation_charge: float
    fourth_variation_charge: float
    uniform_p2468_low_response_bound: float
    high_response_bound: float
    high_residual_bound: float
    maximum_permitted_low_response_bound: float
    cross_response_bound: float
    schur_determinant: float
    schur_spectral_radius: float
    schur_low_correction_bound: float
    schur_high_correction_bound: float
    schur_energy_correction_bound: float
    correction_radius_margin: float
    finite_angular_taylor_certified: bool
    conditional_schur_budget_verified: bool
    conditional_correction_subordinate: bool
    outward_scalar_arithmetic_certified: bool
    slice_invariance_certified: bool
    uniform_l200_low_block: bool
    nonzero_high_base_transport: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def conditional_budget_verified(self) -> bool:
        return bool(
            self.finite_angular_taylor_certified
            and self.conditional_schur_budget_verified
            and self.conditional_correction_subordinate
            and self.outward_scalar_arithmetic_certified
            and not self.slice_invariance_certified
            and not self.uniform_l200_low_block
            and not self.nonzero_high_base_transport
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status == "conditional_budget_only"
        )


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _nonnegative_real(value, name)
    if scalar == 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _float_upper(value: Decimal) -> float:
    candidate = float(value)
    if not math.isfinite(candidate):
        raise ValueError("outward scalar upper bound must be finite")
    return math.nextafter(candidate, math.inf)


def _float_lower(value: Decimal) -> float:
    candidate = float(value)
    if not math.isfinite(candidate):
        raise ValueError("outward scalar lower bound must be finite")
    return math.nextafter(candidate, -math.inf)


def evaluate_chapter6_wlc_p2468_slice_response_bound(
    *,
    center_low_response_bound: float,
    center_cubic_frobenius_upper: float,
    uniform_fourth_frobenius_upper: float,
    working_energy_radius: float,
    certified_p2468_energy_radius: float,
    high_response_bound: float,
    high_residual_bound: float,
) -> Chapter6WLCP2468SliceResponseBound:
    """Evaluate a finite-angular Taylor bound and conditional scalar budget.

    For a zero-high-base displacement ``x`` in the P2468 slice,

    ``||D2 F(x)|| <= a0 + ||D3 F(0)|| R + ||D4 F|| R^2 / 2``.

    The resulting restricted low response is combined with the complementary
    high response through the positive-form cross bound ``sqrt(a d)``.  The
    correction may have a nonzero high component, so this theorem deliberately
    does not assert invariance of the zero-high-base slice.
    """

    center_low = _positive_real(
        center_low_response_bound,
        "center_low_response_bound",
    )
    cubic = _nonnegative_real(
        center_cubic_frobenius_upper,
        "center_cubic_frobenius_upper",
    )
    fourth = _nonnegative_real(
        uniform_fourth_frobenius_upper,
        "uniform_fourth_frobenius_upper",
    )
    radius = _positive_real(
        working_energy_radius,
        "working_energy_radius",
    )
    certified_radius = _positive_real(
        certified_p2468_energy_radius,
        "certified_p2468_energy_radius",
    )
    high = _positive_real(high_response_bound, "high_response_bound")
    residual = _positive_real(high_residual_bound, "high_residual_bound")
    if radius > certified_radius:
        raise ValueError(
            "working_energy_radius exceeds the certified P2468 energy radius"
        )

    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        one = Decimal(1)
        two = Decimal(2)
        four = Decimal(4)
        center_decimal = Decimal.from_float(center_low)
        cubic_decimal = Decimal.from_float(cubic)
        fourth_decimal = Decimal.from_float(fourth)
        radius_decimal = Decimal.from_float(radius)
        high_decimal = Decimal.from_float(high)
        residual_decimal = Decimal.from_float(residual)

        third_decimal = cubic_decimal * radius_decimal
        fourth_charge_decimal = (
            fourth_decimal * radius_decimal * radius_decimal / two
        )
        uniform_low_decimal = (
            center_decimal + third_decimal + fourth_charge_decimal
        )
        third_charge = _float_upper(third_decimal)
        fourth_charge = _float_upper(fourth_charge_decimal)
        uniform_low = _float_upper(uniform_low_decimal)

        low_decimal = Decimal.from_float(uniform_low)
        cross_decimal = (low_decimal * high_decimal).sqrt()
        cross = _float_upper(cross_decimal)
        cross_upper_decimal = Decimal.from_float(cross)
        determinant_decimal = (
            (one - low_decimal) * (one - high_decimal)
            - cross_upper_decimal * cross_upper_decimal
        )
        if determinant_decimal <= 0:
            raise ValueError("Schur determinant must be strictly positive")
        spectral_decimal = (
            low_decimal
            + high_decimal
            + (
                (low_decimal - high_decimal) ** 2
                + four * cross_upper_decimal**2
            ).sqrt()
        ) / two
        low_correction_decimal = (
            cross_upper_decimal * residual_decimal / determinant_decimal
        )
        high_correction_decimal = (
            (one - low_decimal)
            * residual_decimal
            / determinant_decimal
        )
        correction_decimal = (
            low_correction_decimal**2 + high_correction_decimal**2
        ).sqrt()

        radius_ratio = radius_decimal / residual_decimal
        quadratic = radius_ratio**2 - one
        if quadratic <= 0:
            raise ValueError(
                "working radius must exceed the high residual bound"
            )
        gap = (
            high_decimal
            + (
                high_decimal**2
                + four * high_decimal * quadratic
            ).sqrt()
        ) / (two * quadratic)
        maximum_low_decimal = one - high_decimal - gap
        if maximum_low_decimal <= 0:
            raise ValueError(
                "working radius does not admit a positive low block"
            )

        determinant = _float_lower(determinant_decimal)
        spectral_radius = _float_upper(spectral_decimal)
        low_correction = _float_upper(low_correction_decimal)
        high_correction = _float_upper(high_correction_decimal)
        correction = _float_upper(correction_decimal)
        maximum_low = _float_lower(maximum_low_decimal)
        margin = _float_lower(radius_decimal - Decimal.from_float(correction))

    taylor_certified = bool(radius <= certified_radius)
    conditional_schur_budget = bool(
        taylor_certified
        and uniform_low < maximum_low
        and 0.0 < determinant
        and spectral_radius < 1.0
    )
    subordinate = bool(conditional_schur_budget and margin > 0.0)
    outward_certified = bool(
        all(
            math.isfinite(value)
            for value in (
                third_charge,
                fourth_charge,
                uniform_low,
                cross,
                determinant,
                spectral_radius,
                low_correction,
                high_correction,
                correction,
                maximum_low,
                margin,
            )
        )
        and Decimal.from_float(cross) ** 2
        >= Decimal.from_float(uniform_low) * high_decimal
    )
    status = (
        "conditional_budget_only"
        if subordinate and outward_certified
        else "not_verified"
    )
    return Chapter6WLCP2468SliceResponseBound(
        center_low_response_bound=center_low,
        center_cubic_frobenius_upper=cubic,
        uniform_fourth_frobenius_upper=fourth,
        working_energy_radius=radius,
        certified_p2468_energy_radius=certified_radius,
        third_variation_charge=third_charge,
        fourth_variation_charge=fourth_charge,
        uniform_p2468_low_response_bound=uniform_low,
        high_response_bound=high,
        high_residual_bound=residual,
        maximum_permitted_low_response_bound=maximum_low,
        cross_response_bound=cross,
        schur_determinant=determinant,
        schur_spectral_radius=spectral_radius,
        schur_low_correction_bound=low_correction,
        schur_high_correction_bound=high_correction,
        schur_energy_correction_bound=correction,
        correction_radius_margin=margin,
        finite_angular_taylor_certified=taylor_certified,
        conditional_schur_budget_verified=conditional_schur_budget,
        conditional_correction_subordinate=subordinate,
        outward_scalar_arithmetic_certified=outward_certified,
        slice_invariance_certified=False,
        uniform_l200_low_block=False,
        nonzero_high_base_transport=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=status,
    )

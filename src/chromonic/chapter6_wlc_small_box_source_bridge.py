"""Small-box Schur target for the Chapter 6 continuum-source bridge."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_wlc_componentwise_schur import (
    evaluate_chapter6_componentwise_schur_target,
)


@dataclass(frozen=True)
class Chapter6WLCSmallBoxSourceBridge:
    """Certified small low box and the remaining finite-band cross target."""

    low_response_bound: float
    high_response_bound: float
    high_residual_bound: float
    low_coordinate_radius: float
    low_dimension: int
    total_cross_ceiling: float
    exterior_cross_upper: float
    finite_band_cross_target: float
    center_p10_p200_cross_diagnostic: float
    center_p10_p200_diagnostic_margin: float
    small_box_response_certified: bool
    exterior_cross_certified: bool
    authoritative_source_evaluated: bool
    orthogonal_sector_reduction_certified: bool
    finite_band_target_derived: bool
    center_p10_p200_diagnostic_below_target: bool
    finite_band_cross_certified: bool
    localized_transport_certified: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            0.0 < self.low_response_bound < 1.0
            and 0.0 < self.high_response_bound < 1.0
            and self.high_residual_bound > 0.0
            and self.low_coordinate_radius > 0.0
            and self.low_dimension > 0
            and 0.0 < self.exterior_cross_upper < self.total_cross_ceiling
            and 0.0
            < self.finite_band_cross_target
            < self.total_cross_ceiling
            and self.center_p10_p200_diagnostic_margin
            == (
                self.finite_band_cross_target
                - self.center_p10_p200_cross_diagnostic
            )
            and self.small_box_response_certified
            and self.exterior_cross_certified
            and self.authoritative_source_evaluated
            and self.orthogonal_sector_reduction_certified
            and self.finite_band_target_derived
            and self.center_p10_p200_diagnostic_below_target
            and not self.finite_band_cross_certified
            and not self.localized_transport_certified
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_wlc_small_box_source_bridge_closed"
        )


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _downward_orthogonal_remainder(
    total_upper: float,
    exterior_upper: float,
) -> float:
    """Return a downward binary64 bound for sqrt(total^2-exterior^2)."""

    total = _nonnegative_real(total_upper, "total_upper")
    exterior = _nonnegative_real(exterior_upper, "exterior_upper")
    if exterior >= total:
        raise ValueError("exterior cross exhausts the total cross target")
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_FLOOR
        total_decimal = Decimal.from_float(total)
        exterior_decimal = Decimal.from_float(exterior)
        remainder = total_decimal**2 - exterior_decimal**2
        if remainder <= 0:
            raise ValueError("exterior cross exhausts the total cross target")
        root = remainder.sqrt()
    candidate = math.nextafter(float(root), 0.0)
    while candidate * candidate + exterior * exterior > total * total:
        candidate = math.nextafter(candidate, 0.0)
    if not math.isfinite(candidate) or candidate <= 0.0:
        raise ValueError("finite-band cross target must be positive")
    return candidate


def evaluate_chapter6_wlc_small_box_source_bridge(
    *,
    low_response_bound: float,
    high_response_bound: float,
    high_residual_bound: float,
    low_coordinate_radius: float,
    low_dimension: int,
    exterior_cross_upper: float,
    center_p10_p200_cross_diagnostic: float,
    small_box_response_certified: bool,
    exterior_cross_certified: bool,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCSmallBoxSourceBridge:
    """Derive the finite P10-P240 target left by a certified P242+ tail."""

    radius = _nonnegative_real(
        low_coordinate_radius,
        "low_coordinate_radius",
    )
    if radius <= 0.0:
        raise ValueError("low_coordinate_radius must be positive")
    dimension = _positive_integer(low_dimension, "low_dimension")
    exterior = _nonnegative_real(
        exterior_cross_upper,
        "exterior_cross_upper",
    )
    diagnostic = _nonnegative_real(
        center_p10_p200_cross_diagnostic,
        "center_p10_p200_cross_diagnostic",
    )
    small_box = _boolean(
        small_box_response_certified,
        "small_box_response_certified",
    )
    exterior_closed = _boolean(
        exterior_cross_certified,
        "exterior_cross_certified",
    )
    authoritative = _boolean(
        authoritative_source_evaluated,
        "authoritative_source_evaluated",
    )
    target = evaluate_chapter6_componentwise_schur_target(
        low_response_bound=low_response_bound,
        high_response_bound=high_response_bound,
        high_residual_bound=high_residual_bound,
        permitted_low_correction=radius,
        low_dimension=dimension,
        asymmetric_coordinate_box=True,
    )
    total = float(target.maximum_magnitude_cross_response)
    finite_band = _downward_orthogonal_remainder(total, exterior)
    margin = float(finite_band - diagnostic)
    target_derived = bool(
        small_box
        and exterior_closed
        and authoritative
        and target.closed
        and finite_band > 0.0
    )
    diagnostic_below = bool(diagnostic < finite_band)
    closed = bool(target_derived and diagnostic_below)
    return Chapter6WLCSmallBoxSourceBridge(
        low_response_bound=float(target.low_response_bound),
        high_response_bound=float(target.high_response_bound),
        high_residual_bound=float(target.high_residual_bound),
        low_coordinate_radius=radius,
        low_dimension=dimension,
        total_cross_ceiling=total,
        exterior_cross_upper=exterior,
        finite_band_cross_target=finite_band,
        center_p10_p200_cross_diagnostic=diagnostic,
        center_p10_p200_diagnostic_margin=margin,
        small_box_response_certified=small_box,
        exterior_cross_certified=exterior_closed,
        authoritative_source_evaluated=authoritative,
        orthogonal_sector_reduction_certified=True,
        finite_band_target_derived=target_derived,
        center_p10_p200_diagnostic_below_target=diagnostic_below,
        finite_band_cross_certified=False,
        localized_transport_certified=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_wlc_small_box_source_bridge_closed"
            if closed
            else "chapter6_wlc_small_box_source_bridge_open"
        ),
    )

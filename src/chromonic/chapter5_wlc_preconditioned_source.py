"""Two-block radii certificate for the continuum Chapter 5 source.

The theorem is algebraic and fail closed.  Scientific promotion requires
independent certificates for every supplied block and residual bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCPreconditionedSourceCertificate:
    """Radii-polynomial certificate in low/high interaction-energy norms."""

    center_low_response_bound: float
    low_response_variation_bound: float
    high_response_on_ball: float
    low_residual_bound: float
    high_residual_bound: float
    proposed_low_radius: float
    proposed_high_radius: float
    certified_working_radius: float
    proposed_total_radius: float
    low_inverse_norm_bound: float
    cross_block_bound: float
    majorant_matrix: np.ndarray
    preconditioned_residual_vector: np.ndarray
    proposed_radius_vector: np.ndarray
    image_radius_vector: np.ndarray
    invariance_slacks: np.ndarray
    majorant_spectral_radius: float
    weighted_contraction_bound: float
    arithmetic_allowance: float
    directed_rounding_closed: bool
    rectangle_inside_certified_ball: bool
    center_low_block_certified: bool
    low_variation_certified: bool
    high_block_certified: bool
    residual_certified: bool
    positive_block_structure_certified: bool
    algebraic_radii_closed: bool
    source_enclosed: bool
    locally_unique: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _upper_float(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _lower_float(value: Decimal) -> float:
    return math.nextafter(float(value), -math.inf)


def certify_chapter5_wlc_preconditioned_source(
    *,
    center_low_response_bound: float,
    low_response_variation_bound: float,
    high_response_on_ball: float,
    low_residual_bound: float,
    high_residual_bound: float,
    proposed_low_radius: float,
    proposed_high_radius: float,
    certified_working_radius: float,
    center_low_block_certified: bool,
    low_variation_certified: bool,
    high_block_certified: bool,
    residual_certified: bool,
    positive_block_structure_certified: bool,
) -> Chapter5WLCPreconditionedSourceCertificate:
    """Apply a block-diagonal Newton preconditioner to a positive response.

    Let ``B`` be the fixed-mass positive response, split into low and high
    angular sectors.  The low preconditioner is ``(I-B_LL(center))^-1`` and
    the high preconditioner is the identity.  Positivity gives
    ``||B_LH|| <= sqrt(||B_LL|| ||B_HH||)``.  The returned two-by-two matrix
    therefore majorizes the derivative of the preconditioned fixed-point map
    on the proposed rectangle.
    """

    low = _nonnegative_real(
        center_low_response_bound,
        "center_low_response_bound",
    )
    if low >= 1.0:
        raise ValueError("center_low_response_bound must be less than one")
    variation = _nonnegative_real(
        low_response_variation_bound,
        "low_response_variation_bound",
    )
    high = _nonnegative_real(
        high_response_on_ball,
        "high_response_on_ball",
    )
    low_residual = _nonnegative_real(low_residual_bound, "low_residual_bound")
    high_residual = _nonnegative_real(
        high_residual_bound,
        "high_residual_bound",
    )
    low_radius = _positive_real(proposed_low_radius, "proposed_low_radius")
    high_radius = _positive_real(proposed_high_radius, "proposed_high_radius")
    working_radius = _positive_real(
        certified_working_radius,
        "certified_working_radius",
    )
    flags = (
        _flag(center_low_block_certified, "center_low_block_certified"),
        _flag(low_variation_certified, "low_variation_certified"),
        _flag(high_block_certified, "high_block_certified"),
        _flag(residual_certified, "residual_certified"),
        _flag(
            positive_block_structure_certified,
            "positive_block_structure_certified",
        ),
    )

    with localcontext() as context:
        context.prec = 60
        context.rounding = ROUND_CEILING
        one = Decimal(1)
        low_decimal = Decimal.from_float(low)
        variation_decimal = Decimal.from_float(variation)
        high_decimal = Decimal.from_float(high)
        low_residual_decimal = Decimal.from_float(low_residual)
        high_residual_decimal = Decimal.from_float(high_residual)
        low_radius_decimal = Decimal.from_float(low_radius)
        high_radius_decimal = Decimal.from_float(high_radius)
        inverse_decimal = one / (one - low_decimal)
        low_on_ball_decimal = low_decimal + variation_decimal
        cross_decimal = (low_on_ball_decimal * high_decimal).sqrt()
        m00 = inverse_decimal * variation_decimal
        m01 = inverse_decimal * cross_decimal
        m10 = cross_decimal
        m11 = high_decimal
        y0 = inverse_decimal * low_residual_decimal
        y1 = high_residual_decimal
        image0 = y0 + m00 * low_radius_decimal + m01 * high_radius_decimal
        image1 = y1 + m10 * low_radius_decimal + m11 * high_radius_decimal
        weighted_decimal = max(
            (m00 * low_radius_decimal + m01 * high_radius_decimal)
            / low_radius_decimal,
            (m10 * low_radius_decimal + m11 * high_radius_decimal)
            / high_radius_decimal,
        )
        # Collatz-Wielandt: for this positive radius vector, the maximum
        # component ratio is an outward upper bound on the spectral radius.
        spectral_decimal = weighted_decimal
        total_radius_decimal = (
            low_radius_decimal * low_radius_decimal
            + high_radius_decimal * high_radius_decimal
        ).sqrt()
        context.rounding = ROUND_FLOOR
        slack0 = low_radius_decimal - image0
        slack1 = high_radius_decimal - image1

    inverse = _upper_float(inverse_decimal)
    cross = _upper_float(cross_decimal)
    majorant = np.asarray(
        [
            [_upper_float(m00), _upper_float(m01)],
            [_upper_float(m10), _upper_float(m11)],
        ],
        dtype=float,
    )
    residual = np.asarray(
        [_upper_float(y0), _upper_float(y1)],
        dtype=float,
    )
    radii = np.asarray([low_radius, high_radius], dtype=float)
    image = np.asarray(
        [_upper_float(image0), _upper_float(image1)],
        dtype=float,
    )
    slacks = np.asarray(
        [_lower_float(slack0), _lower_float(slack1)],
        dtype=float,
    )
    spectral_radius = _upper_float(spectral_decimal)
    weighted_contraction = _upper_float(weighted_decimal)
    total_radius = _upper_float(total_radius_decimal)
    arithmetic = float(
        max(
            math.ulp(value)
            for value in (
                inverse,
                cross,
                spectral_radius,
                weighted_contraction,
                *majorant.ravel(),
                *residual,
                *image,
                *slacks,
            )
        )
    )
    directed_closed = bool(
        np.all(np.isfinite(majorant))
        and np.all(np.isfinite(residual))
        and np.all(np.isfinite(image))
        and np.all(np.isfinite(slacks))
        and math.isfinite(spectral_radius)
        and math.isfinite(weighted_contraction)
        and math.isfinite(total_radius)
    )
    rectangle_inside = bool(total_radius < working_radius)
    algebraic_closed = bool(
        directed_closed
        and rectangle_inside
        and np.all(majorant >= 0.0)
        and spectral_radius < 1.0
        and weighted_contraction < 1.0
        and np.all(slacks > 0.0)
    )
    certified = bool(algebraic_closed and all(flags))
    return Chapter5WLCPreconditionedSourceCertificate(
        center_low_response_bound=low,
        low_response_variation_bound=variation,
        high_response_on_ball=high,
        low_residual_bound=low_residual,
        high_residual_bound=high_residual,
        proposed_low_radius=low_radius,
        proposed_high_radius=high_radius,
        certified_working_radius=working_radius,
        proposed_total_radius=total_radius,
        low_inverse_norm_bound=inverse,
        cross_block_bound=cross,
        majorant_matrix=_readonly(majorant),
        preconditioned_residual_vector=_readonly(residual),
        proposed_radius_vector=_readonly(radii),
        image_radius_vector=_readonly(image),
        invariance_slacks=_readonly(slacks),
        majorant_spectral_radius=spectral_radius,
        weighted_contraction_bound=weighted_contraction,
        arithmetic_allowance=arithmetic,
        directed_rounding_closed=directed_closed,
        rectangle_inside_certified_ball=rectangle_inside,
        center_low_block_certified=flags[0],
        low_variation_certified=flags[1],
        high_block_certified=flags[2],
        residual_certified=flags[3],
        positive_block_structure_certified=flags[4],
        algebraic_radii_closed=algebraic_closed,
        source_enclosed=certified,
        locally_unique=certified,
        status=(
            "chapter5_wlc_preconditioned_source_certified"
            if certified
            else "chapter5_wlc_preconditioned_source_open"
        ),
    )

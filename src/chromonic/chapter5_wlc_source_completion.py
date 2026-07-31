"""Compose certified angular-response inputs into a Chapter 5 source theorem."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_preconditioned_source import (
    Chapter5WLCPreconditionedSourceCertificate,
    certify_chapter5_wlc_preconditioned_source,
)


@dataclass(frozen=True)
class Chapter5WLCSourceCompletionCertificate:
    """Anisotropic Taylor ledger followed by the two-block radii theorem."""

    low_radius: float
    high_radius: float
    tensor_domain_low_radius: float
    tensor_domain_high_radius: float
    variation_low_radius: float
    variation_high_radius: float
    low_mode_variation_bound: float
    high_induced_variation_bound: float
    total_low_block_variation_bound: float
    taylor_inputs_certified: bool
    rectangle_inside_tensor_domain: bool
    radii_certificate: Chapter5WLCPreconditionedSourceCertificate
    rectangle_inside_certified_ball: bool
    algebraic_radii_closed: bool
    source_enclosed: bool
    locally_unique: bool
    status: str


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


def _nonnegative(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _positive(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def certify_chapter5_wlc_source_completion(
    *,
    center_low_response_bound: float,
    high_response_on_ball: float,
    low_residual_bound: float,
    high_residual_bound: float,
    low_radius: float,
    high_radius: float,
    certified_working_radius: float,
    low_cubic_response_bound: float,
    high_cubic_response_bound: float,
    low_quartic_response_bound: float,
    one_high_quartic_response_bound: float,
    two_high_quartic_response_bound: float,
    center_low_block_certified: bool,
    high_block_certified: bool,
    residual_certified: bool,
    low_cubic_certified: bool,
    high_cubic_certified: bool,
    low_quartic_certified: bool,
    one_high_quartic_certified: bool,
    two_high_quartic_certified: bool,
    positive_block_structure_certified: bool,
    tensor_domain_low_radius: float | None = None,
    tensor_domain_high_radius: float | None = None,
    variation_low_radius: float | None = None,
    variation_high_radius: float | None = None,
) -> Chapter5WLCSourceCompletionCertificate:
    """Close the stationary source after an anisotropic Taylor decomposition.

    For a low displacement ``u`` and a high displacement ``v``, the supplied
    derivative enclosures imply

    ``delta <= C3L |u| + C3H |v|``

    ``+ 1/2 C4L |u|^2 + C4_1 |u| |v| + 1/2 C4_2 |v|^2``.

    The one-high and two-high fourth bounds are kept separate because their
    certified angular-tail estimates differ substantially.  Every bound must
    be uniform on the declared low/high tensor rectangle.  The resulting
    ``delta`` is passed unchanged to the existing two-block preconditioned
    radii theorem.
    """

    low_r = _positive(low_radius, "low_radius")
    high_r = _positive(high_radius, "high_radius")
    working_r = _positive(
        certified_working_radius,
        "certified_working_radius",
    )
    domain_low = (
        low_r
        if tensor_domain_low_radius is None
        else _positive(tensor_domain_low_radius, "tensor_domain_low_radius")
    )
    domain_high = (
        high_r
        if tensor_domain_high_radius is None
        else _positive(tensor_domain_high_radius, "tensor_domain_high_radius")
    )
    if low_r > domain_low:
        raise ValueError("low_radius exceeds tensor_domain_low_radius")
    if high_r > domain_high:
        raise ValueError("high_radius exceeds tensor_domain_high_radius")
    variation_low = (
        low_r
        if variation_low_radius is None
        else _positive(variation_low_radius, "variation_low_radius")
    )
    variation_high = (
        high_r
        if variation_high_radius is None
        else _positive(variation_high_radius, "variation_high_radius")
    )
    if variation_low < low_r:
        raise ValueError("variation_low_radius must cover low_radius")
    if variation_high < high_r:
        raise ValueError("variation_high_radius must cover high_radius")
    if variation_low > domain_low:
        raise ValueError(
            "variation_low_radius exceeds tensor_domain_low_radius"
        )
    if variation_high > domain_high:
        raise ValueError(
            "variation_high_radius exceeds tensor_domain_high_radius"
        )

    c3_low = _nonnegative(
        low_cubic_response_bound,
        "low_cubic_response_bound",
    )
    c3_high = _nonnegative(
        high_cubic_response_bound,
        "high_cubic_response_bound",
    )
    c4_low = _nonnegative(
        low_quartic_response_bound,
        "low_quartic_response_bound",
    )
    c4_one_high = _nonnegative(
        one_high_quartic_response_bound,
        "one_high_quartic_response_bound",
    )
    c4_two_high = _nonnegative(
        two_high_quartic_response_bound,
        "two_high_quartic_response_bound",
    )
    taylor_flags = (
        _flag(low_cubic_certified, "low_cubic_certified"),
        _flag(high_cubic_certified, "high_cubic_certified"),
        _flag(low_quartic_certified, "low_quartic_certified"),
        _flag(
            one_high_quartic_certified,
            "one_high_quartic_certified",
        ),
        _flag(
            two_high_quartic_certified,
            "two_high_quartic_certified",
        ),
    )

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        low_d = Decimal.from_float(variation_low)
        high_d = Decimal.from_float(variation_high)
        low_variation_d = (
            Decimal.from_float(c3_low) * low_d
            + Decimal("0.5") * Decimal.from_float(c4_low) * low_d * low_d
        )
        high_variation_d = (
            Decimal.from_float(c3_high) * high_d
            + Decimal.from_float(c4_one_high) * low_d * high_d
            + Decimal("0.5")
            * Decimal.from_float(c4_two_high)
            * high_d
            * high_d
        )
        total_variation_d = low_variation_d + high_variation_d

    low_variation = _upper(low_variation_d)
    high_variation = _upper(high_variation_d)
    total_variation = _upper(total_variation_d)
    taylor_certified = bool(all(taylor_flags))

    radii = certify_chapter5_wlc_preconditioned_source(
        center_low_response_bound=center_low_response_bound,
        low_response_variation_bound=total_variation,
        high_response_on_ball=high_response_on_ball,
        low_residual_bound=low_residual_bound,
        high_residual_bound=high_residual_bound,
        proposed_low_radius=low_r,
        proposed_high_radius=high_r,
        certified_working_radius=working_r,
        center_low_block_certified=center_low_block_certified,
        low_variation_certified=taylor_certified,
        high_block_certified=high_block_certified,
        residual_certified=residual_certified,
        positive_block_structure_certified=(
            positive_block_structure_certified
        ),
    )
    source_enclosed = bool(radii.source_enclosed)
    return Chapter5WLCSourceCompletionCertificate(
        low_radius=low_r,
        high_radius=high_r,
        tensor_domain_low_radius=domain_low,
        tensor_domain_high_radius=domain_high,
        variation_low_radius=variation_low,
        variation_high_radius=variation_high,
        low_mode_variation_bound=low_variation,
        high_induced_variation_bound=high_variation,
        total_low_block_variation_bound=total_variation,
        taylor_inputs_certified=taylor_certified,
        rectangle_inside_tensor_domain=True,
        radii_certificate=radii,
        rectangle_inside_certified_ball=(
            radii.rectangle_inside_certified_ball
        ),
        algebraic_radii_closed=radii.algebraic_radii_closed,
        source_enclosed=source_enclosed,
        locally_unique=bool(radii.locally_unique),
        status=(
            "chapter5_wlc_source_completion_certified"
            if source_enclosed
            else "chapter5_wlc_source_completion_open"
        ),
    )

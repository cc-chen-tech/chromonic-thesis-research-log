"""Positive two-block Schur bounds for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Chapter6WLCSchurSlavingBound:
    """Minimal componentwise correction for one positive two-block map."""

    low_response_bound: float
    high_response_bound: float
    cross_response_bound: float
    low_residual_bound: float
    high_residual_bound: float
    schur_determinant: float
    spectral_radius: float
    low_correction_bound: float
    high_correction_bound: float
    euclidean_correction_bound: float
    one_block_correction_bound: float
    improvement_factor: float
    positive_form_cross_closed: bool
    conditional_schur_slaving_closed: bool
    uniform_block_bounds_certified: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.positive_form_cross_closed
            and self.conditional_schur_slaving_closed
            and not self.uniform_block_bounds_certified
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status == "chapter6_wlc_conditional_schur_slaving_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCPSDWorkingBallTarget:
    """Largest low-block bound allowed by a pure-high residual ball."""

    high_response_bound: float
    high_residual_bound: float
    working_radius: float
    residual_radius_ratio: float
    minimum_schur_gap: float
    maximum_low_response_bound: float
    cross_response_bound_at_ceiling: float
    one_block_maximum_low_response_bound: float
    allowable_low_response_improvement: float
    target_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.target_closed
            and self.status == "chapter6_wlc_psd_working_ball_target_closed"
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


def _positive_real(value: object, name: str) -> float:
    scalar = _nonnegative_real(value, name)
    if scalar == 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def evaluate_chapter6_wlc_schur_slaving_bound(
    *,
    low_response_bound: float,
    high_response_bound: float,
    cross_response_bound: float,
    low_residual_bound: float,
    high_residual_bound: float,
) -> Chapter6WLCSchurSlavingBound:
    """Solve ``r = y + K r`` for a symmetric positive block majorant.

    The scalar matrix is ``K = [[a, b], [b, d]]``.  Its entries must also
    satisfy ``b^2 <= a d``, the cross estimate inherited from a positive
    self-adjoint response operator.
    """

    low = _nonnegative_real(low_response_bound, "low_response_bound")
    high = _nonnegative_real(high_response_bound, "high_response_bound")
    cross = _nonnegative_real(cross_response_bound, "cross_response_bound")
    low_residual = _nonnegative_real(
        low_residual_bound,
        "low_residual_bound",
    )
    high_residual = _nonnegative_real(
        high_residual_bound,
        "high_residual_bound",
    )
    if low >= 1.0 or high >= 1.0:
        raise ValueError("diagonal response bounds must be strictly below one")

    scale = max(1.0, low * high, cross * cross)
    tolerance = 64.0 * np.finfo(float).eps * scale
    if cross * cross > low * high + tolerance:
        raise ValueError("cross response bound violates positive-form closure")

    determinant = float((1.0 - low) * (1.0 - high) - cross * cross)
    if determinant <= tolerance:
        raise ValueError("Schur determinant must be strictly positive")
    spectral_radius = float(
        0.5
        * (
            low
            + high
            + math.sqrt((low - high) ** 2 + 4.0 * cross * cross)
        )
    )
    if spectral_radius >= 1.0:
        raise ValueError("positive block majorant must be a contraction")

    low_correction = float(
        (
            (1.0 - high) * low_residual
            + cross * high_residual
        )
        / determinant
    )
    high_correction = float(
        (
            cross * low_residual
            + (1.0 - low) * high_residual
        )
        / determinant
    )
    correction = float(math.hypot(low_correction, high_correction))
    residual = float(math.hypot(low_residual, high_residual))
    block_sum = float(low + high)
    one_block = (
        float(residual / (1.0 - block_sum))
        if block_sum < 1.0
        else float("inf")
    )
    if correction == 0.0:
        improvement = 1.0 if one_block == 0.0 else float("inf")
    else:
        improvement = float(one_block / correction)

    return Chapter6WLCSchurSlavingBound(
        low_response_bound=low,
        high_response_bound=high,
        cross_response_bound=cross,
        low_residual_bound=low_residual,
        high_residual_bound=high_residual,
        schur_determinant=determinant,
        spectral_radius=spectral_radius,
        low_correction_bound=low_correction,
        high_correction_bound=high_correction,
        euclidean_correction_bound=correction,
        one_block_correction_bound=one_block,
        improvement_factor=improvement,
        positive_form_cross_closed=True,
        conditional_schur_slaving_closed=True,
        uniform_block_bounds_certified=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status="chapter6_wlc_conditional_schur_slaving_closed",
    )


def evaluate_chapter6_wlc_psd_working_ball_target(
    *,
    high_response_bound: float,
    high_residual_bound: float,
    working_radius: float,
) -> Chapter6WLCPSDWorkingBallTarget:
    """Invert the pure-high Schur condition at a prescribed energy radius.

    With the positive-form cross estimate ``b <= sqrt(a d)``, the correction
    norm at equality is

    ``y sqrt((1-a)^2 + a d) / (1-a-d)``.

    Solving this expression for ``a`` yields the largest ballwise low response
    that would keep the correction inside ``working_radius``.
    """

    high = _positive_real(high_response_bound, "high_response_bound")
    residual = _positive_real(high_residual_bound, "high_residual_bound")
    radius = _positive_real(working_radius, "working_radius")
    if high >= 1.0:
        raise ValueError("high_response_bound must be strictly below one")
    if residual >= radius:
        raise ValueError("high residual must be strictly below working radius")

    radius_ratio = float(radius / residual)
    quadratic = float(radius_ratio * radius_ratio - 1.0)
    gap = float(
        (
            high
            + math.sqrt(high * high + 4.0 * high * quadratic)
        )
        / (2.0 * quadratic)
    )
    maximum_low = float(1.0 - high - gap)
    if maximum_low <= 0.0:
        raise ValueError("working radius does not admit a positive low block")
    cross = float(math.sqrt(maximum_low * high))
    one_block_maximum = float(1.0 - high - residual / radius)
    improvement = float(maximum_low - one_block_maximum)
    target_closed = bool(
        0.0 < one_block_maximum < maximum_low < 1.0 - high
        and improvement > 0.0
    )
    return Chapter6WLCPSDWorkingBallTarget(
        high_response_bound=high,
        high_residual_bound=residual,
        working_radius=radius,
        residual_radius_ratio=radius_ratio,
        minimum_schur_gap=gap,
        maximum_low_response_bound=maximum_low,
        cross_response_bound_at_ceiling=cross,
        one_block_maximum_low_response_bound=one_block_maximum,
        allowable_low_response_improvement=improvement,
        target_closed=target_closed,
        status=(
            "chapter6_wlc_psd_working_ball_target_closed"
            if target_closed
            else "chapter6_wlc_psd_working_ball_target_not_closed"
        ),
    )

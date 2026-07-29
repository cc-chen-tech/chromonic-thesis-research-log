"""Correlation-preserving source transfer for retained WLC response blocks."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCCorrelatedSourceTensorBlock:
    """One retained response block transported by mixed source tensors."""

    signed_order: int
    center_separation_lower_bound: float
    low_source_tensor_norm_upper: float
    high_source_tensor_norm_upper: float
    low_energy_radius: float
    high_energy_radius: float
    response_variation_upper_bound: float
    transferred_separation_lower_bound: float
    every_mixed_tensor_enclosed: bool
    common_source_correlations_preserved: bool
    correlated_source_tensor_response_transferred: bool
    continuum_high_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.low_source_tensor_norm_upper >= 0.0
            and self.high_source_tensor_norm_upper >= 0.0
            and self.low_energy_radius > 0.0
            and self.high_energy_radius > 0.0
            and self.every_mixed_tensor_enclosed
            and self.common_source_correlations_preserved
            and self.correlated_source_tensor_response_transferred
            and math.isfinite(self.response_variation_upper_bound)
            and self.response_variation_upper_bound >= 0.0
            and math.isfinite(self.transferred_separation_lower_bound)
            and self.transferred_separation_lower_bound > 0.0
            and not self.continuum_high_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_correlated_source_tensor_block_transferred"
        )


def _finite_real(
    value: object,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    if positive and scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _upper(value: Decimal) -> float:
    scalar = float(value)
    return 0.0 if scalar == 0.0 else math.nextafter(scalar, math.inf)


def certify_chapter5_wlc_correlated_source_tensor_block(
    *,
    signed_order: int,
    center_separation_lower_bound: float,
    low_source_tensor_norm_upper: float,
    high_source_tensor_norm_upper: float,
    low_energy_radius: float,
    high_energy_radius: float,
    every_mixed_tensor_enclosed: bool,
) -> Chapter5WLCCorrelatedSourceTensorBlock:
    """Integrate uniform mixed tensors over the two source energy balls.

    If ``C_l=D_(u_l) B_m`` is enclosed uniformly on the source tube, then

    ``||Delta B_m|| <= r_L sqrt(sum_(l<=8)||C_l||_F^2)``

    ``                 + r_H sqrt(sum_(l>=10)||C_l||_F^2)``.

    This keeps all generator entries correlated through the common source
    coefficient vector and uses no finite-difference cancellation.
    """

    if isinstance(signed_order, (bool, np.bool_)) or not isinstance(
        signed_order,
        (Integral, np.integer),
    ):
        raise TypeError("signed_order must be an integer")
    order = int(signed_order)
    center_separation = _finite_real(
        center_separation_lower_bound,
        "center_separation_lower_bound",
        positive=True,
    )
    low_tensor = _finite_real(
        low_source_tensor_norm_upper,
        "low_source_tensor_norm_upper",
        nonnegative=True,
    )
    high_tensor = _finite_real(
        high_source_tensor_norm_upper,
        "high_source_tensor_norm_upper",
        nonnegative=True,
    )
    low_radius = _finite_real(
        low_energy_radius,
        "low_energy_radius",
        positive=True,
    )
    high_radius = _finite_real(
        high_energy_radius,
        "high_energy_radius",
        positive=True,
    )
    tensors_enclosed = _flag(
        every_mixed_tensor_enclosed,
        "every_mixed_tensor_enclosed",
    )

    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        variation_d = (
            Decimal.from_float(low_radius)
            * Decimal.from_float(low_tensor)
            + Decimal.from_float(high_radius)
            * Decimal.from_float(high_tensor)
        )
    variation_upper = _upper(variation_d)
    transferred_lower = math.nextafter(
        center_separation - variation_upper,
        -math.inf,
    )
    transferred = bool(tensors_enclosed and transferred_lower > 0.0)
    return Chapter5WLCCorrelatedSourceTensorBlock(
        signed_order=order,
        center_separation_lower_bound=center_separation,
        low_source_tensor_norm_upper=low_tensor,
        high_source_tensor_norm_upper=high_tensor,
        low_energy_radius=low_radius,
        high_energy_radius=high_radius,
        response_variation_upper_bound=variation_upper,
        transferred_separation_lower_bound=transferred_lower,
        every_mixed_tensor_enclosed=tensors_enclosed,
        common_source_correlations_preserved=True,
        correlated_source_tensor_response_transferred=transferred,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_correlated_source_tensor_block_transferred"
            if transferred
            else "chapter5_wlc_correlated_source_tensor_block_open"
        ),
    )

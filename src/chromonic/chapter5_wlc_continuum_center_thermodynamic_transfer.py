"""P20-relative transfer of an Arb thermodynamic seed to the continuum source."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_arb_reduced_thermodynamic_center import (
    Chapter5WLCArbReducedThermodynamicCenter,
)


@dataclass(frozen=True)
class Chapter5WLCContinuumCenterThermodynamicTransfer:
    finite_center: Chapter5WLCArbReducedThermodynamicCenter
    molecular_density: float
    finite_to_p20_low_upper: float
    finite_to_p20_high_upper: float
    exact_to_finite_low_upper: float
    exact_to_finite_high_upper: float
    multiplier_correction_upper: float
    reduced_free_energy_correction_upper: float
    multiplier_residual_interval: tuple[float, float]
    pressure_residual_interval: tuple[float, float]
    common_tangent_residual_interval: tuple[float, float]
    p20_relative_source_enclosed: bool
    density_transport_enclosed: bool
    reduced_free_energy_identity_applied: bool
    thermodynamic_value_transfer: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.finite_center.closed
            and self.molecular_density > 0.0
            and self.multiplier_correction_upper >= 0.0
            and self.reduced_free_energy_correction_upper >= 0.0
            and self.p20_relative_source_enclosed
            and self.density_transport_enclosed
            and self.reduced_free_energy_identity_applied
            and self.thermodynamic_value_transfer
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_continuum_center_thermodynamic_transfer_enclosed"
        )


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(value: object, name: str) -> float:
    result = _finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _vector(value: object, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size == 0 or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be a finite nonempty vector")
    return result


def _norm_upper(value: np.ndarray) -> float:
    return math.nextafter(float(np.linalg.norm(value)), math.inf)


def _expand(
    interval: tuple[float, float],
    radius: float,
) -> tuple[float, float]:
    return (
        math.nextafter(interval[0] - radius, -math.inf),
        math.nextafter(interval[1] + radius, math.inf),
    )


def certify_chapter5_wlc_continuum_center_thermodynamic_transfer(
    *,
    finite_center: Chapter5WLCArbReducedThermodynamicCenter,
    molecular_density: float,
    p20_source_low: object,
    p20_source_high: object,
    finite_source_low: object,
    finite_source_high: object,
    exact_source_to_p20_low_upper: float,
    exact_source_to_p20_high_upper: float,
    density_offset: float,
    stationary_source_density_derivative_low_upper: float,
    stationary_source_density_derivative_high_upper: float,
    low_multiplier_gradient_upper: float,
    high_multiplier_gradient_upper: float,
    response_operator_norm_upper: float,
) -> Chapter5WLCContinuumCenterThermodynamicTransfer:
    """Transfer a finite-angular center without pressure-only cancellation.

    The exact source at the finite center density is reached by the triangle
    ``finite -> P20 -> exact(P20 density) -> exact(finite density)``.
    Multiplier variation is first order in that displacement.  The reduced
    free-energy/common-tangent variation is second order because both endpoint
    sources are fixed-mass stationary points.  Pressure is reconstructed only
    through the exact triangular thermodynamic identity.
    """

    if not isinstance(
        finite_center,
        Chapter5WLCArbReducedThermodynamicCenter,
    ):
        raise TypeError("finite_center must be a typed Arb center")
    if not finite_center.closed:
        raise ValueError("finite_center must be enclosed")
    density = _positive(molecular_density, "molecular_density")
    p20_low = _vector(p20_source_low, "p20_source_low")
    p20_high = _vector(p20_source_high, "p20_source_high")
    finite_low = _vector(finite_source_low, "finite_source_low")
    finite_high = _vector(finite_source_high, "finite_source_high")
    if p20_low.shape != finite_low.shape or p20_high.shape != finite_high.shape:
        raise ValueError("P20 and finite source blocks must align")
    exact_low = _nonnegative(
        exact_source_to_p20_low_upper,
        "exact_source_to_p20_low_upper",
    )
    exact_high = _nonnegative(
        exact_source_to_p20_high_upper,
        "exact_source_to_p20_high_upper",
    )
    delta_rho = _nonnegative(density_offset, "density_offset")
    derivative_low = _nonnegative(
        stationary_source_density_derivative_low_upper,
        "stationary_source_density_derivative_low_upper",
    )
    derivative_high = _nonnegative(
        stationary_source_density_derivative_high_upper,
        "stationary_source_density_derivative_high_upper",
    )
    gradient_low = _nonnegative(
        low_multiplier_gradient_upper,
        "low_multiplier_gradient_upper",
    )
    gradient_high = _nonnegative(
        high_multiplier_gradient_upper,
        "high_multiplier_gradient_upper",
    )
    response = _nonnegative(
        response_operator_norm_upper,
        "response_operator_norm_upper",
    )
    finite_gap_low = _norm_upper(finite_low - p20_low)
    finite_gap_high = _norm_upper(finite_high - p20_high)

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        rho = Decimal.from_float(density)
        low = (
            Decimal.from_float(finite_gap_low)
            + Decimal.from_float(exact_low)
            + Decimal.from_float(delta_rho)
            * Decimal.from_float(derivative_low)
        )
        high = (
            Decimal.from_float(finite_gap_high)
            + Decimal.from_float(exact_high)
            + Decimal.from_float(delta_rho)
            * Decimal.from_float(derivative_high)
        )
        multiplier = (
            Decimal.from_float(gradient_low) * low
            + Decimal.from_float(gradient_high) * high
        )
        free_energy = (
            rho
            * (Decimal(1) + Decimal.from_float(response))
            * (low * low + high * high)
            / Decimal(2)
        )
        pressure = free_energy + rho * multiplier

    exact_to_finite_low = math.nextafter(float(low), math.inf)
    exact_to_finite_high = math.nextafter(float(high), math.inf)
    multiplier_upper = math.nextafter(float(multiplier), math.inf)
    free_energy_upper = math.nextafter(float(free_energy), math.inf)
    pressure_upper = math.nextafter(float(pressure), math.inf)
    multiplier_interval = _expand(
        finite_center.multiplier_residual_interval,
        multiplier_upper,
    )
    tangent_interval = _expand(
        finite_center.common_tangent_residual_interval,
        free_energy_upper,
    )
    pressure_interval = _expand(
        finite_center.pressure_residual_interval,
        pressure_upper,
    )
    return Chapter5WLCContinuumCenterThermodynamicTransfer(
        finite_center=finite_center,
        molecular_density=density,
        finite_to_p20_low_upper=finite_gap_low,
        finite_to_p20_high_upper=finite_gap_high,
        exact_to_finite_low_upper=exact_to_finite_low,
        exact_to_finite_high_upper=exact_to_finite_high,
        multiplier_correction_upper=multiplier_upper,
        reduced_free_energy_correction_upper=free_energy_upper,
        multiplier_residual_interval=multiplier_interval,
        pressure_residual_interval=pressure_interval,
        common_tangent_residual_interval=tangent_interval,
        p20_relative_source_enclosed=True,
        density_transport_enclosed=True,
        reduced_free_energy_identity_applied=True,
        thermodynamic_value_transfer=True,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_continuum_center_thermodynamic_transfer_enclosed"
        ),
    )

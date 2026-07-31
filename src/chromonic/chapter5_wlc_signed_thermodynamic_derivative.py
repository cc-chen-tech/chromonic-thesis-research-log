"""Signed derivative envelope for the reduced Chapter 5 coexistence system."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCSignedThermodynamicDerivative:
    """Upper-sign certificate for both physical multiplier derivatives."""

    nematic_density_interval: tuple[float, float]
    isotropic_density_interval: tuple[float, float]
    source_derivative_defect_low_upper: float
    source_derivative_defect_high_upper: float
    source_derivative_displacement_low_upper: float
    source_derivative_displacement_high_upper: float
    center_multiplier_source_pairing: float
    multiplier_source_pairing_upper: float
    center_multiplier_derivative_pairing: float
    multiplier_derivative_pairing_upper: float
    normalized_mass_susceptibility_interval: tuple[float, float]
    nematic_effective_derivative_lower: float
    nematic_effective_derivative_upper: float
    constant_field_density_derivative: float
    nematic_physical_derivative_lower: float
    nematic_physical_derivative_upper: float
    isotropic_physical_derivative_lower: float
    isotropic_physical_derivative_upper: float
    endpoint_density_gap_lower: float
    reduced_jacobian_determinant_lower: float
    source_derivative_enclosed: bool
    nematic_derivative_strictly_negative: bool
    isotropic_derivative_strictly_negative: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.nematic_density_interval[0]
            < self.nematic_density_interval[1]
            and self.isotropic_density_interval[0]
            < self.isotropic_density_interval[1]
            and self.source_derivative_defect_low_upper >= 0.0
            and self.source_derivative_defect_high_upper >= 0.0
            and self.source_derivative_displacement_low_upper >= 0.0
            and self.source_derivative_displacement_high_upper >= 0.0
            and self.nematic_physical_derivative_lower
            <= self.nematic_physical_derivative_upper < 0.0
            and self.isotropic_physical_derivative_upper < 0.0
            and self.endpoint_density_gap_lower > 0.0
            and self.reduced_jacobian_determinant_lower > 0.0
            and self.source_derivative_enclosed
            and self.nematic_derivative_strictly_negative
            and self.isotropic_derivative_strictly_negative
            and self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_signed_thermodynamic_derivative_enclosed"
        )


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive(value: object, name: str) -> float:
    scalar = _finite(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _nonnegative(value: object, name: str) -> float:
    scalar = _finite(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _interval(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be a two-tuple")
    lower = _finite(value[0], f"{name}[0]")
    upper = _finite(value[1], f"{name}[1]")
    if not lower < upper:
        raise ValueError(f"{name} must be strictly ordered")
    return lower, upper


def _vector(value: object, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size == 0 or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be a finite nonempty vector")
    return result


def _norm_upper(value: np.ndarray) -> float:
    return math.nextafter(float(np.linalg.norm(value)), math.inf)


def _matrix_norm_upper(value: np.ndarray) -> float:
    return math.nextafter(float(np.linalg.norm(value, ord=2)), math.inf)


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _lower(value: Decimal) -> float:
    return math.nextafter(float(value), -math.inf)


def certify_chapter5_wlc_signed_thermodynamic_derivative(
    *,
    center_nematic_density: float,
    nematic_density_interval: tuple[float, float],
    isotropic_density_interval: tuple[float, float],
    center_source_low: object,
    center_source_high: object,
    source_low_radius: float,
    source_high_radius: float,
    center_multiplier_gradient_low: object,
    center_multiplier_gradient_high: object,
    low_multiplier_gradient_deviation_upper: float,
    high_multiplier_gradient_absolute_upper: float,
    center_source_derivative_low: object,
    center_source_derivative_high: object,
    center_response_low_low: object,
    center_response_low_high_norm: float,
    center_response_high_low_norm: float,
    center_response_high_high_norm: float,
    continuum_low_low_deviation_upper: float,
    continuum_cross_block_upper: float,
    continuum_high_block_upper: float,
    low_inverse_norm_upper: float,
    preconditioned_majorant_matrix: object,
    normalized_mass_susceptibility_interval: tuple[float, float],
    isotropic_physical_derivative_interval: tuple[float, float],
    constant_field_density_derivative: float,
) -> Chapter5WLCSignedThermodynamicDerivative:
    """Enclose the signed reduced common-tangent Jacobian.

    Along the stationary nematic source,

    ``lambda_eff' = -1/chi_abs + (a,x)/(2 rho) + (a,x')``.

    The supplied susceptibility is the normalized quantity
    ``chi_abs / rho``, so the first term is
    ``-1 / (rho * chi_normalized)``.  The remaining source derivative is
    localized relative to the finite P20 derivative by the same positive
    two-block majorant used in the continuum source theorem.  The low raw
    defect is multiplied by the certified low Newton inverse before the
    two-by-two solve.
    """

    density = _positive(center_nematic_density, "center_nematic_density")
    rho_n = _interval(nematic_density_interval, "nematic_density_interval")
    rho_i = _interval(isotropic_density_interval, "isotropic_density_interval")
    if not rho_n[0] < density < rho_n[1]:
        raise ValueError("center nematic density must lie inside its interval")
    x_low = _vector(center_source_low, "center_source_low")
    x_high = _vector(center_source_high, "center_source_high")
    a_low = _vector(
        center_multiplier_gradient_low,
        "center_multiplier_gradient_low",
    )
    a_high = _vector(
        center_multiplier_gradient_high,
        "center_multiplier_gradient_high",
    )
    u_low = _vector(
        center_source_derivative_low,
        "center_source_derivative_low",
    )
    u_high = _vector(
        center_source_derivative_high,
        "center_source_derivative_high",
    )
    if (
        x_low.shape != a_low.shape
        or x_low.shape != u_low.shape
        or x_high.shape != a_high.shape
        or x_high.shape != u_high.shape
    ):
        raise ValueError("center source, gradient, and derivative blocks must align")
    b_low = np.asarray(center_response_low_low, dtype=float)
    if (
        b_low.shape != (x_low.size, x_low.size)
        or np.any(~np.isfinite(b_low))
    ):
        raise ValueError("center_response_low_low must match the low block")
    source_r_low = _positive(source_low_radius, "source_low_radius")
    source_r_high = _positive(source_high_radius, "source_high_radius")
    da_low = _nonnegative(
        low_multiplier_gradient_deviation_upper,
        "low_multiplier_gradient_deviation_upper",
    )
    a_high_absolute = _nonnegative(
        high_multiplier_gradient_absolute_upper,
        "high_multiplier_gradient_absolute_upper",
    )
    b0_lh = _nonnegative(
        center_response_low_high_norm,
        "center_response_low_high_norm",
    )
    b0_hl = _nonnegative(
        center_response_high_low_norm,
        "center_response_high_low_norm",
    )
    b0_hh = _nonnegative(
        center_response_high_high_norm,
        "center_response_high_high_norm",
    )
    db_ll = _nonnegative(
        continuum_low_low_deviation_upper,
        "continuum_low_low_deviation_upper",
    )
    cross = _nonnegative(
        continuum_cross_block_upper,
        "continuum_cross_block_upper",
    )
    high = _nonnegative(
        continuum_high_block_upper,
        "continuum_high_block_upper",
    )
    low_inverse = _positive(low_inverse_norm_upper, "low_inverse_norm_upper")
    constant_derivative = _positive(
        constant_field_density_derivative,
        "constant_field_density_derivative",
    )
    isotropic_derivative = _interval(
        isotropic_physical_derivative_interval,
        "isotropic_physical_derivative_interval",
    )
    susceptibility = _interval(
        normalized_mass_susceptibility_interval,
        "normalized_mass_susceptibility_interval",
    )
    if susceptibility[0] <= 0.0:
        raise ValueError(
            "normalized_mass_susceptibility_interval must be positive"
        )
    majorant = np.asarray(preconditioned_majorant_matrix, dtype=float)
    if (
        majorant.shape != (2, 2)
        or np.any(~np.isfinite(majorant))
        or np.any(majorant < 0.0)
    ):
        raise ValueError(
            "preconditioned_majorant_matrix must be finite and nonnegative"
        )

    x_norm = (_norm_upper(x_low), _norm_upper(x_high))
    a_norm = (_norm_upper(a_low), _norm_upper(a_high))
    u_norm = (_norm_upper(u_low), _norm_upper(u_high))
    b0_ll = _matrix_norm_upper(b_low)
    density_radius = math.nextafter(
        max(density - rho_n[0], rho_n[1] - density),
        math.inf,
    )
    rho_lower = rho_n[0]
    da_high = math.nextafter(a_high_absolute + a_norm[1], math.inf)

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        half = Decimal("0.5")
        rho0_d = Decimal.from_float(density)
        rho_lower_d = Decimal.from_float(rho_lower)
        density_radius_d = Decimal.from_float(density_radius)
        rx0 = Decimal.from_float(source_r_low)
        rx1 = Decimal.from_float(source_r_high)
        dx0 = Decimal.from_float(da_low)
        dx1 = Decimal.from_float(da_high)
        x0 = Decimal.from_float(x_norm[0])
        x1 = Decimal.from_float(x_norm[1])
        a0 = Decimal.from_float(a_norm[0])
        a1 = Decimal.from_float(a_norm[1])
        u0 = Decimal.from_float(u_norm[0])
        u1 = Decimal.from_float(u_norm[1])
        bll = Decimal.from_float(b0_ll)
        b_lh = Decimal.from_float(b0_lh)
        b_hl = Decimal.from_float(b0_hl)
        b_hh = Decimal.from_float(b0_hh)
        db = Decimal.from_float(db_ll)
        bcross = Decimal.from_float(cross)
        bhigh = Decimal.from_float(high)

        center_n_low = a0 + half * x0 + half * (
            bll * x0 + b_lh * x1
        )
        center_n_high = a1 + half * x1 + half * (
            b_hl * x0 + b_hh * x1
        )
        delta_n_low = dx0 + half * rx0 + half * (
            db * (x0 + rx0)
            + (bcross + b_lh) * (x1 + rx1)
        )
        delta_n_high = dx1 + half * rx1 + half * (
            (bcross + b_hl) * (x0 + rx0)
            + (bhigh + b_hh) * (x1 + rx1)
        )
        delta_c_low = (
            delta_n_low / rho_lower_d
            + center_n_low
            * density_radius_d
            / (rho0_d * rho_lower_d)
        )
        delta_c_high = (
            delta_n_high / rho_lower_d
            + center_n_high
            * density_radius_d
            / (rho0_d * rho_lower_d)
        )
        delta_b_u_low = db * u0 + (bcross + b_lh) * u1
        delta_b_u_high = (
            (bcross + b_hl) * u0 + (bhigh + b_hh) * u1
        )
        q0 = Decimal.from_float(low_inverse) * (
            delta_c_low + delta_b_u_low
        )
        q1 = delta_c_high + delta_b_u_high

        one = Decimal(1)
        m00 = Decimal.from_float(float(majorant[0, 0]))
        m01 = Decimal.from_float(float(majorant[0, 1]))
        m10 = Decimal.from_float(float(majorant[1, 0]))
        m11 = Decimal.from_float(float(majorant[1, 1]))
        determinant = (one - m00) * (one - m11) - m01 * m10
        context.rounding = ROUND_FLOOR
        determinant_lower = _lower(determinant)
        if (
            determinant_lower <= 0.0
            or float(majorant[0, 0]) >= 1.0
            or float(majorant[1, 1]) >= 1.0
        ):
            raise ValueError("preconditioned majorant must be a positive contraction")
        context.rounding = ROUND_CEILING
        y0 = ((one - m11) * q0 + m01 * q1) / determinant
        y1 = (m10 * q0 + (one - m00) * q1) / determinant

        center_ax = Decimal.from_float(
            float(np.dot(a_low, x_low) + np.dot(a_high, x_high))
        )
        center_au = Decimal.from_float(
            float(np.dot(a_low, u_low) + np.dot(a_high, u_high))
        )
        ax_upper = center_ax + a0 * rx0 + dx0 * (x0 + rx0)
        ax_upper += a1 * rx1 + dx1 * (x1 + rx1)
        au_upper = center_au + a0 * y0 + dx0 * (u0 + y0)
        au_upper += a1 * y1 + dx1 * (u1 + y1)
        ax_deviation = ax_upper - center_ax
        au_deviation = au_upper - center_au
        ax_lower = center_ax - ax_deviation
        au_lower = center_au - au_deviation
        if ax_lower <= 0:
            raise ValueError(
                "multiplier-source pairing must stay positive on the box"
            )
        rho_upper_d = Decimal.from_float(rho_n[1])
        susceptibility_lower_d = Decimal.from_float(susceptibility[0])
        susceptibility_upper_d = Decimal.from_float(susceptibility[1])
        context.rounding = ROUND_FLOOR
        effective_lower = (
            -one / (rho_lower_d * susceptibility_lower_d)
            + ax_lower / (Decimal(2) * rho_upper_d)
            + au_lower
        )
        context.rounding = ROUND_CEILING
        effective_upper = (
            -one / (rho_upper_d * susceptibility_upper_d)
            + ax_upper / (Decimal(2) * rho_lower_d)
            + au_upper
        )
        physical_lower = (
            effective_lower - Decimal.from_float(constant_derivative)
        )
        physical_upper = (
            effective_upper - Decimal.from_float(constant_derivative)
        )

    source_closed = bool(
        determinant_lower > 0.0
        and _upper(y0) >= 0.0
        and _upper(y1) >= 0.0
    )
    nematic_lower = _lower(physical_lower)
    nematic_upper = _upper(physical_upper)
    nematic_negative = bool(source_closed and nematic_upper < 0.0)
    isotropic_negative = bool(isotropic_derivative[1] < 0.0)
    density_gap = math.nextafter(rho_n[0] - rho_i[1], -math.inf)
    determinant_lower_reduced = (
        math.nextafter(
            density_gap
            * (-isotropic_derivative[1])
            * (-nematic_upper),
            -math.inf,
        )
        if density_gap > 0.0
        and nematic_negative
        and isotropic_negative
        else 0.0
    )
    transferred = bool(
        source_closed
        and nematic_negative
        and isotropic_negative
        and density_gap > 0.0
        and determinant_lower_reduced > 0.0
    )
    return Chapter5WLCSignedThermodynamicDerivative(
        nematic_density_interval=rho_n,
        isotropic_density_interval=rho_i,
        source_derivative_defect_low_upper=_upper(q0),
        source_derivative_defect_high_upper=_upper(q1),
        source_derivative_displacement_low_upper=_upper(y0),
        source_derivative_displacement_high_upper=_upper(y1),
        center_multiplier_source_pairing=float(
            np.dot(a_low, x_low) + np.dot(a_high, x_high)
        ),
        multiplier_source_pairing_upper=_upper(ax_upper),
        center_multiplier_derivative_pairing=float(
            np.dot(a_low, u_low) + np.dot(a_high, u_high)
        ),
        multiplier_derivative_pairing_upper=_upper(au_upper),
        normalized_mass_susceptibility_interval=susceptibility,
        nematic_effective_derivative_lower=_lower(effective_lower),
        nematic_effective_derivative_upper=_upper(effective_upper),
        constant_field_density_derivative=constant_derivative,
        nematic_physical_derivative_lower=nematic_lower,
        nematic_physical_derivative_upper=nematic_upper,
        isotropic_physical_derivative_lower=isotropic_derivative[0],
        isotropic_physical_derivative_upper=isotropic_derivative[1],
        endpoint_density_gap_lower=density_gap,
        reduced_jacobian_determinant_lower=determinant_lower_reduced,
        source_derivative_enclosed=source_closed,
        nematic_derivative_strictly_negative=nematic_negative,
        isotropic_derivative_strictly_negative=isotropic_negative,
        thermodynamic_derivative_transfer=transferred,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_signed_thermodynamic_derivative_enclosed"
            if transferred
            else "chapter5_wlc_signed_thermodynamic_derivative_open"
        ),
    )

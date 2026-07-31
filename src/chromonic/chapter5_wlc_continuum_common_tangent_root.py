"""Two-density Krawczyk theorem for the reduced continuum binodal."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc_interval_root import (
    KrawczykRootCertificate,
    certify_krawczyk_root,
)


@dataclass(frozen=True)
class Chapter5WLCContinuumCommonTangentRoot:
    """Local root certificate after eliminating the stationary N source."""

    center_densities: tuple[float, float]
    density_radii: tuple[float, float]
    center_residual_interval: tuple[
        tuple[float, float],
        tuple[float, float],
    ]
    isotropic_multiplier_derivative_interval: tuple[float, float]
    nematic_multiplier_derivative_interval: tuple[float, float]
    jacobian_lower: np.ndarray
    jacobian_upper: np.ndarray
    center_inverse: np.ndarray
    tail_gap_lower: float
    thermodynamic_value_transfer: bool
    thermodynamic_derivative_transfer: bool
    krawczyk: KrawczykRootCertificate
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.thermodynamic_value_transfer
            and self.thermodynamic_derivative_transfer
            and self.tail_gap_lower > 0.0
            and self.krawczyk.certified_unique
            and self.joint_interval_newton
            and self.continuous_coexistence_root_certified
            and self.status
            == "chapter5_wlc_continuum_common_tangent_root_certified"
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


def _pair(value: object, name: str) -> tuple[float, float]:
    try:
        raw = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a pair") from error
    if len(raw) != 2:
        raise ValueError(f"{name} must be a pair")
    return _finite(raw[0], f"{name}[0]"), _finite(raw[1], f"{name}[1]")


def _interval(value: object, name: str) -> tuple[float, float]:
    lower, upper = _pair(value, name)
    if lower > upper:
        raise ValueError(f"{name} must be ordered")
    return lower, upper


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _mul_interval(
    left: tuple[float, float],
    right: tuple[float, float],
) -> tuple[float, float]:
    down = []
    up = []
    for first in left:
        for second in right:
            with localcontext() as context:
                context.prec = 80
                context.rounding = ROUND_FLOOR
                down.append(
                    Decimal.from_float(first) * Decimal.from_float(second)
                )
            with localcontext() as context:
                context.prec = 80
                context.rounding = ROUND_CEILING
                up.append(
                    Decimal.from_float(first) * Decimal.from_float(second)
                )
    return (
        math.nextafter(float(min(down)), -math.inf),
        math.nextafter(float(max(up)), math.inf),
    )


def _readonly(matrix: np.ndarray) -> np.ndarray:
    result = np.asarray(matrix, dtype=float).copy()
    result.setflags(write=False)
    return result


def certify_chapter5_wlc_continuum_common_tangent_root(
    *,
    center_densities: tuple[float, float],
    density_radii: tuple[float, float],
    center_residual_lower: tuple[float, float],
    center_residual_upper: tuple[float, float],
    isotropic_multiplier_derivative_interval: tuple[float, float],
    nematic_multiplier_derivative_interval: tuple[float, float],
    tail_gap_lower: float,
    thermodynamic_value_transfer: bool,
    thermodynamic_derivative_transfer: bool,
) -> Chapter5WLCContinuumCommonTangentRoot:
    """Certify the multiplier/pressure root in endpoint-density variables.

    After eliminating the stationary nematic source, use residuals
    ``R_mu=mu_I-mu_N`` and
    ``R_T=(Pi_I-Pi_N)+rho_N R_mu``.  Thermodynamic consistency gives

    ``D R_T=((rho_N-rho_I) mu_I', R_mu)``.

    No pressure-only cancellation is assumed: the center common-tangent
    interval must already come from the joint reduced-free-energy/multiplier
    identity.
    """

    densities = _pair(center_densities, "center_densities")
    if densities[0] <= 0.0 or densities[1] <= densities[0]:
        raise ValueError("center_densities must be positive and ordered")
    radii = (
        _positive(density_radii[0], "density_radii[0]"),
        _positive(density_radii[1], "density_radii[1]"),
    )
    residual_lower = _pair(center_residual_lower, "center_residual_lower")
    residual_upper = _pair(center_residual_upper, "center_residual_upper")
    if any(
        residual_lower[index] > residual_upper[index]
        for index in range(2)
    ):
        raise ValueError("center residual interval must be ordered")
    derivative_i = _interval(
        isotropic_multiplier_derivative_interval,
        "isotropic_multiplier_derivative_interval",
    )
    derivative_n = _interval(
        nematic_multiplier_derivative_interval,
        "nematic_multiplier_derivative_interval",
    )
    if derivative_i[1] >= 0.0 or derivative_n[1] >= 0.0:
        raise ValueError("both physical multiplier derivatives must be negative")
    gap = _positive(tail_gap_lower, "tail_gap_lower")
    value_transfer = _flag(
        thermodynamic_value_transfer,
        "thermodynamic_value_transfer",
    )
    derivative_transfer = _flag(
        thermodynamic_derivative_transfer,
        "thermodynamic_derivative_transfer",
    )
    rho_i = (
        math.nextafter(densities[0] - radii[0], -math.inf),
        math.nextafter(densities[0] + radii[0], math.inf),
    )
    rho_n = (
        math.nextafter(densities[1] - radii[1], -math.inf),
        math.nextafter(densities[1] + radii[1], math.inf),
    )
    if rho_i[0] <= 0.0 or rho_i[1] >= rho_n[0]:
        raise ValueError("density box must stay positive with separated endpoints")

    density_gap = (
        math.nextafter(rho_n[0] - rho_i[1], -math.inf),
        math.nextafter(rho_n[1] - rho_i[0], math.inf),
    )
    tangent_i = _mul_interval(density_gap, derivative_i)
    multiplier_variation = math.nextafter(
        max(abs(derivative_i[0]), abs(derivative_i[1])) * radii[0]
        + max(abs(derivative_n[0]), abs(derivative_n[1])) * radii[1],
        math.inf,
    )
    tangent_n = (
        math.nextafter(
            residual_lower[0] - multiplier_variation,
            -math.inf,
        ),
        math.nextafter(
            residual_upper[0] + multiplier_variation,
            math.inf,
        ),
    )
    jacobian_lower = np.asarray(
        [
            [derivative_i[0], -derivative_n[1]],
            [tangent_i[0], tangent_n[0]],
        ],
        dtype=float,
    )
    jacobian_upper = np.asarray(
        [
            [derivative_i[1], -derivative_n[0]],
            [tangent_i[1], tangent_n[1]],
        ],
        dtype=float,
    )
    midpoint = 0.5 * (jacobian_lower + jacobian_upper)
    determinant = float(np.linalg.det(midpoint))
    if not math.isfinite(determinant) or determinant == 0.0:
        raise ValueError("midpoint reduced Jacobian must be nonsingular")
    center_inverse = np.linalg.inv(midpoint)
    krawczyk = certify_krawczyk_root(
        center_residual=None,
        center_residual_lower=residual_lower,
        center_residual_upper=residual_upper,
        center_inverse=center_inverse,
        jacobian_lower=jacobian_lower,
        jacobian_upper=jacobian_upper,
        box_radii=radii,
        tail_gap_lower=gap,
    )
    certified = bool(
        value_transfer
        and derivative_transfer
        and krawczyk.certified_unique
    )
    return Chapter5WLCContinuumCommonTangentRoot(
        center_densities=densities,
        density_radii=radii,
        center_residual_interval=(
            (residual_lower[0], residual_upper[0]),
            (residual_lower[1], residual_upper[1]),
        ),
        isotropic_multiplier_derivative_interval=derivative_i,
        nematic_multiplier_derivative_interval=derivative_n,
        jacobian_lower=_readonly(jacobian_lower),
        jacobian_upper=_readonly(jacobian_upper),
        center_inverse=_readonly(center_inverse),
        tail_gap_lower=gap,
        thermodynamic_value_transfer=value_transfer,
        thermodynamic_derivative_transfer=derivative_transfer,
        krawczyk=krawczyk,
        joint_interval_newton=certified,
        continuous_coexistence_root_certified=certified,
        status=(
            "chapter5_wlc_continuum_common_tangent_root_certified"
            if certified
            else "chapter5_wlc_continuum_common_tangent_root_open"
        ),
    )

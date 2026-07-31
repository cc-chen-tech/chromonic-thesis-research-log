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


@dataclass(frozen=True)
class Chapter5WLCContinuumCommonTangentBranchTube:
    """Uniform local root tube around an affine log-persistence predictor."""

    center_densities: tuple[float, float]
    log_persistence_tangent: tuple[float, float]
    log_persistence_half_width: float
    remainder_radii: tuple[float, float]
    point_residual_interval: tuple[
        tuple[float, float],
        tuple[float, float],
    ]
    predictor_residual_interval: tuple[
        tuple[float, float],
        tuple[float, float],
    ]
    jacobian_lower: np.ndarray
    jacobian_upper: np.ndarray
    log_persistence_residual_derivative_interval: tuple[
        tuple[float, float],
        tuple[float, float],
    ]
    predictor_residual_derivative_interval: tuple[
        tuple[float, float],
        tuple[float, float],
    ]
    correlated_predictor_derivative_enclosed: bool
    center_inverse: np.ndarray
    tail_gap_lower: float
    continuum_parameter_value_transfer: bool
    continuum_parameter_derivative_transfer: bool
    krawczyk: KrawczykRootCertificate
    certified_uniform_unique: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.log_persistence_half_width > 0.0
            and self.tail_gap_lower > 0.0
            and self.continuum_parameter_value_transfer
            and self.continuum_parameter_derivative_transfer
            and self.krawczyk.certified_unique
            and self.certified_uniform_unique
            and self.status
            == "chapter5_wlc_continuum_branch_tube_certified"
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


def _matrix_2(value: object, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (2, 2) or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be a finite 2-by-2 matrix")
    return result


def _fixed_interval_matvec(
    lower: np.ndarray,
    upper: np.ndarray,
    vector: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    result_lower = np.empty(2, dtype=float)
    result_upper = np.empty(2, dtype=float)
    for row in range(2):
        entry_lower = 0.0
        entry_upper = 0.0
        for column in range(2):
            product = _mul_interval(
                (float(lower[row, column]), float(upper[row, column])),
                (vector[column], vector[column]),
            )
            entry_lower = math.nextafter(
                entry_lower + product[0],
                -math.inf,
            )
            entry_upper = math.nextafter(
                entry_upper + product[1],
                math.inf,
            )
        result_lower[row] = entry_lower
        result_upper[row] = entry_upper
    return result_lower, result_upper


def certify_chapter5_wlc_continuum_common_tangent_branch_tube(
    *,
    center_densities: tuple[float, float],
    log_persistence_tangent: tuple[float, float],
    log_persistence_half_width: float,
    remainder_radii: tuple[float, float],
    point_residual_lower: tuple[float, float],
    point_residual_upper: tuple[float, float],
    jacobian_lower: object,
    jacobian_upper: object,
    log_persistence_residual_derivative_lower: tuple[float, float],
    log_persistence_residual_derivative_upper: tuple[float, float],
    center_inverse: object,
    tail_gap_lower: float,
    continuum_parameter_value_transfer: bool,
    continuum_parameter_derivative_transfer: bool,
    predictor_residual_derivative_lower: tuple[float, float] | None = None,
    predictor_residual_derivative_upper: tuple[float, float] | None = None,
) -> Chapter5WLCContinuumCommonTangentBranchTube:
    """Certify a nonzero log-``l_p`` interval around an affine predictor.

    Write ``s=log(l_p/l_p0)`` and
    ``rho=rho0+t*s+y``.  On a product enclosure for ``(s,y)``, the residual
    derivative along the predictor is ``J t + partial_s R``.  Its interval
    norm is integrated over ``|s|<=h`` before the ordinary Krawczyk image is
    evaluated in the remainder box for ``y``.

    The two continuum-transfer flags are deliberately independent of the
    numerical inclusion.  Missing angular-tail control therefore cannot be
    disguised as a certified persistence tube.
    """

    densities = _pair(center_densities, "center_densities")
    if densities[0] <= 0.0 or densities[1] <= densities[0]:
        raise ValueError("center_densities must be positive and ordered")
    tangent = _pair(log_persistence_tangent, "log_persistence_tangent")
    half_width = _positive(
        log_persistence_half_width,
        "log_persistence_half_width",
    )
    radii = (
        _positive(remainder_radii[0], "remainder_radii[0]"),
        _positive(remainder_radii[1], "remainder_radii[1]"),
    )
    point_lower = _pair(point_residual_lower, "point_residual_lower")
    point_upper = _pair(point_residual_upper, "point_residual_upper")
    parameter_lower = _pair(
        log_persistence_residual_derivative_lower,
        "log_persistence_residual_derivative_lower",
    )
    parameter_upper = _pair(
        log_persistence_residual_derivative_upper,
        "log_persistence_residual_derivative_upper",
    )
    correlated_supplied = bool(
        predictor_residual_derivative_lower is not None
        or predictor_residual_derivative_upper is not None
    )
    if correlated_supplied and (
        predictor_residual_derivative_lower is None
        or predictor_residual_derivative_upper is None
    ):
        raise ValueError(
            "both correlated predictor derivative bounds must be supplied"
        )
    correlated_lower = (
        _pair(
            predictor_residual_derivative_lower,
            "predictor_residual_derivative_lower",
        )
        if predictor_residual_derivative_lower is not None
        else None
    )
    correlated_upper = (
        _pair(
            predictor_residual_derivative_upper,
            "predictor_residual_derivative_upper",
        )
        if predictor_residual_derivative_upper is not None
        else None
    )
    if any(
        point_lower[index] > point_upper[index]
        or parameter_lower[index] > parameter_upper[index]
        for index in range(2)
    ):
        raise ValueError("residual derivative intervals must be ordered")
    if (
        correlated_lower is not None
        and correlated_upper is not None
        and any(
            correlated_lower[index] > correlated_upper[index]
            for index in range(2)
        )
    ):
        raise ValueError("correlated predictor derivative must be ordered")
    jacobian_lo = _matrix_2(jacobian_lower, "jacobian_lower")
    jacobian_hi = _matrix_2(jacobian_upper, "jacobian_upper")
    if np.any(jacobian_lo > jacobian_hi):
        raise ValueError("jacobian interval must be ordered")
    inverse = _matrix_2(center_inverse, "center_inverse")
    gap = _positive(tail_gap_lower, "tail_gap_lower")
    value_transfer = _flag(
        continuum_parameter_value_transfer,
        "continuum_parameter_value_transfer",
    )
    derivative_transfer = _flag(
        continuum_parameter_derivative_transfer,
        "continuum_parameter_derivative_transfer",
    )

    total_radii = (
        math.nextafter(abs(tangent[0]) * half_width + radii[0], math.inf),
        math.nextafter(abs(tangent[1]) * half_width + radii[1], math.inf),
    )
    if (
        densities[0] - total_radii[0] <= 0.0
        or densities[0] + total_radii[0]
        >= densities[1] - total_radii[1]
    ):
        raise ValueError("the predictor tube must keep positive separated endpoints")

    tangent_lower, tangent_upper = _fixed_interval_matvec(
        jacobian_lo,
        jacobian_hi,
        tangent,
    )
    derivative_lower = np.empty(2, dtype=float)
    derivative_upper = np.empty(2, dtype=float)
    predictor_lower = np.empty(2, dtype=float)
    predictor_upper = np.empty(2, dtype=float)
    for index in range(2):
        if correlated_lower is not None and correlated_upper is not None:
            derivative_lower[index] = correlated_lower[index]
            derivative_upper[index] = correlated_upper[index]
        else:
            derivative_lower[index] = math.nextafter(
                tangent_lower[index] + parameter_lower[index],
                -math.inf,
            )
            derivative_upper[index] = math.nextafter(
                tangent_upper[index] + parameter_upper[index],
                math.inf,
            )
        error = math.nextafter(
            half_width
            * max(
                abs(derivative_lower[index]),
                abs(derivative_upper[index]),
            ),
            math.inf,
        )
        predictor_lower[index] = math.nextafter(
            point_lower[index] - error,
            -math.inf,
        )
        predictor_upper[index] = math.nextafter(
            point_upper[index] + error,
            math.inf,
        )

    krawczyk = certify_krawczyk_root(
        center_residual=None,
        center_residual_lower=predictor_lower,
        center_residual_upper=predictor_upper,
        center_inverse=inverse,
        jacobian_lower=jacobian_lo,
        jacobian_upper=jacobian_hi,
        box_radii=radii,
        tail_gap_lower=gap,
    )
    certified = bool(
        value_transfer
        and derivative_transfer
        and krawczyk.certified_unique
    )
    return Chapter5WLCContinuumCommonTangentBranchTube(
        center_densities=densities,
        log_persistence_tangent=tangent,
        log_persistence_half_width=half_width,
        remainder_radii=radii,
        point_residual_interval=(
            (point_lower[0], point_upper[0]),
            (point_lower[1], point_upper[1]),
        ),
        predictor_residual_interval=(
            (float(predictor_lower[0]), float(predictor_upper[0])),
            (float(predictor_lower[1]), float(predictor_upper[1])),
        ),
        jacobian_lower=_readonly(jacobian_lo),
        jacobian_upper=_readonly(jacobian_hi),
        log_persistence_residual_derivative_interval=(
            (parameter_lower[0], parameter_upper[0]),
            (parameter_lower[1], parameter_upper[1]),
        ),
        predictor_residual_derivative_interval=(
            (float(derivative_lower[0]), float(derivative_upper[0])),
            (float(derivative_lower[1]), float(derivative_upper[1])),
        ),
        correlated_predictor_derivative_enclosed=correlated_supplied,
        center_inverse=_readonly(inverse),
        tail_gap_lower=gap,
        continuum_parameter_value_transfer=value_transfer,
        continuum_parameter_derivative_transfer=derivative_transfer,
        krawczyk=krawczyk,
        certified_uniform_unique=certified,
        status=(
            "chapter5_wlc_continuum_branch_tube_certified"
            if certified
            else "chapter5_wlc_continuum_branch_tube_open"
        ),
    )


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

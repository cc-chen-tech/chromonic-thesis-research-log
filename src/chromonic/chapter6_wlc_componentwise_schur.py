"""Information limits and sharp scalar targets for Chapter 6 Schur transport."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext, ROUND_CEILING
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Chapter6WLCComponentwiseSchurTarget:
    """Necessary scalar cross target for one low-coordinate magnitude."""

    low_response_bound: float
    high_response_bound: float
    high_residual_bound: float
    permitted_low_correction: float
    low_dimension: int
    generic_psd_cross_response: float
    generic_schur_determinant: float
    generic_low_correction_bound: float
    maximum_magnitude_cross_response: float
    target_schur_determinant: float
    target_low_correction_bound: float
    scalar_psd_information_insufficient: bool
    sharp_cross_target_derived: bool
    asymmetric_box_certified_from_scalar_data: bool
    componentwise_correction_localized: bool
    localized_transport_certified: bool
    finite_angular_transport_certified: bool
    uniform_l200_low_block: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.low_dimension > 0
            and self.generic_psd_cross_response
            > self.maximum_magnitude_cross_response
            > 0.0
            and self.generic_schur_determinant > 0.0
            and self.target_schur_determinant > 0.0
            and self.target_low_correction_bound
            <= self.permitted_low_correction
            and self.scalar_psd_information_insufficient
            and self.sharp_cross_target_derived
            and not self.asymmetric_box_certified_from_scalar_data
            and not self.componentwise_correction_localized
            and not self.localized_transport_certified
            and not self.finite_angular_transport_certified
            and not self.uniform_l200_low_block
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_componentwise_schur_information_boundary_closed"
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


def _response_bound(value: object, name: str) -> float:
    scalar = _nonnegative_real(value, name)
    if scalar >= 1.0:
        raise ValueError(f"{name} must be strictly below one")
    return scalar


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _float_upper(value: Decimal) -> float:
    result = float(value)
    if Decimal.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _float_lower(value: Decimal) -> float:
    result = float(value)
    if Decimal.from_float(result) > value:
        result = math.nextafter(result, -math.inf)
    return result


def evaluate_chapter6_componentwise_schur_target(
    *,
    low_response_bound: float,
    high_response_bound: float,
    high_residual_bound: float,
    permitted_low_correction: float,
    low_dimension: int,
    asymmetric_coordinate_box: bool,
) -> Chapter6WLCComponentwiseSchurTarget:
    """Derive the sharp scalar cross ceiling and record its information limit.

    The ceiling controls only the magnitude of the low correction.  Scalar
    positive-semidefinite block data do not determine its direction and hence
    cannot certify a nontrivial asymmetric coordinate box.
    """

    low = _response_bound(low_response_bound, "low_response_bound")
    high = _response_bound(high_response_bound, "high_response_bound")
    residual = _positive_real(high_residual_bound, "high_residual_bound")
    permitted = _positive_real(
        permitted_low_correction,
        "permitted_low_correction",
    )
    dimension = _positive_integer(low_dimension, "low_dimension")
    if not isinstance(asymmetric_coordinate_box, bool):
        raise TypeError("asymmetric_coordinate_box must be a boolean")

    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        one = Decimal(1)
        four = Decimal(4)
        low_decimal = Decimal.from_float(low)
        high_decimal = Decimal.from_float(high)
        residual_decimal = Decimal.from_float(residual)
        permitted_decimal = Decimal.from_float(permitted)

        generic_cross_decimal = (low_decimal * high_decimal).sqrt()
        generic_cross = _float_upper(generic_cross_decimal)
        generic_cross_decimal = Decimal.from_float(generic_cross)
        generic_determinant_decimal = (
            (one - low_decimal) * (one - high_decimal)
            - generic_cross_decimal**2
        )
        if generic_determinant_decimal <= 0:
            raise ValueError("generic PSD Schur determinant must be positive")
        generic_low_decimal = (
            generic_cross_decimal
            * residual_decimal
            / generic_determinant_decimal
        )

        discriminant = (
            residual_decimal**2
            + four
            * permitted_decimal**2
            * (one - low_decimal)
            * (one - high_decimal)
        )
        cross_ceiling_decimal = (
            -residual_decimal + discriminant.sqrt()
        ) / (2 * permitted_decimal)
        cross_ceiling = _float_lower(cross_ceiling_decimal)
        cross_ceiling_decimal = Decimal.from_float(cross_ceiling)
        target_determinant_decimal = (
            (one - low_decimal) * (one - high_decimal)
            - cross_ceiling_decimal**2
        )
        if target_determinant_decimal <= 0:
            raise ValueError("target Schur determinant must be positive")
        target_low_decimal = (
            cross_ceiling_decimal
            * residual_decimal
            / target_determinant_decimal
        )

        generic_determinant = _float_lower(generic_determinant_decimal)
        generic_low = _float_upper(generic_low_decimal)
        target_determinant = _float_lower(target_determinant_decimal)
        target_low = _float_upper(target_low_decimal)

    information_insufficient = bool(
        asymmetric_coordinate_box and generic_low > 0.0
    )
    sharp = bool(
        0.0 < cross_ceiling < generic_cross
        and target_low <= permitted
        and generic_low > permitted
    )
    asymmetric_certified = bool(
        not asymmetric_coordinate_box and generic_low <= permitted
    )
    return Chapter6WLCComponentwiseSchurTarget(
        low_response_bound=low,
        high_response_bound=high,
        high_residual_bound=residual,
        permitted_low_correction=permitted,
        low_dimension=dimension,
        generic_psd_cross_response=generic_cross,
        generic_schur_determinant=generic_determinant,
        generic_low_correction_bound=generic_low,
        maximum_magnitude_cross_response=cross_ceiling,
        target_schur_determinant=target_determinant,
        target_low_correction_bound=target_low,
        scalar_psd_information_insufficient=information_insufficient,
        sharp_cross_target_derived=sharp,
        asymmetric_box_certified_from_scalar_data=asymmetric_certified,
        componentwise_correction_localized=False,
        localized_transport_certified=False,
        finite_angular_transport_certified=False,
        uniform_l200_low_block=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_componentwise_schur_information_boundary_closed"
            if information_insufficient and sharp and not asymmetric_certified
            else "chapter6_componentwise_schur_information_boundary_open"
        ),
    )


def chapter6_adversarial_psd_schur_block(
    *,
    low_response_bound: float,
    high_response_bound: float,
    cross_response_bound: float,
    high_residual_bound: float,
    low_direction: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a PSD response whose low correction points in any unit direction."""

    low = _response_bound(low_response_bound, "low_response_bound")
    high = _response_bound(high_response_bound, "high_response_bound")
    cross = _nonnegative_real(cross_response_bound, "cross_response_bound")
    residual_value = _positive_real(
        high_residual_bound,
        "high_residual_bound",
    )
    direction = np.asarray(low_direction, dtype=float)
    if (
        direction.ndim != 1
        or len(direction) == 0
        or np.any(~np.isfinite(direction))
    ):
        raise ValueError("low_direction must be a finite nonempty vector")
    if not math.isclose(
        float(np.linalg.norm(direction)),
        1.0,
        rel_tol=2e-15,
        abs_tol=2e-15,
    ):
        raise ValueError("low_direction must have unit Euclidean norm")
    scale = max(1.0, low * high, cross * cross)
    if cross * cross > low * high + 64.0 * np.finfo(float).eps * scale:
        raise ValueError("cross_response_bound violates positive semidefiniteness")

    dimension = len(direction)
    response = np.zeros((dimension + 1, dimension + 1), dtype=float)
    response[:dimension, :dimension] = low * np.outer(direction, direction)
    response[:dimension, dimension] = cross * direction
    response[dimension, :dimension] = cross * direction
    response[dimension, dimension] = high
    residual = np.zeros(dimension + 1, dtype=float)
    residual[-1] = residual_value
    return response, residual

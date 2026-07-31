"""Finite L200 response bounds for the Chapter 6 source audit."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Integral, Real

import numpy as np


CHAPTER6_FINITE_BAND_DEGREES = tuple(range(10, 242, 2))


@dataclass(frozen=True)
class Chapter6FixedMassResponsePSDTheorem:
    """PSD identity for eliminating one scalar mass multiplier."""

    log_partition_covariance_psd: bool
    scalar_density_constraint: bool
    normalized_fixed_mass_hessian_identified: bool
    energy_whitening_isometry_certified: bool
    mass_susceptibility_positive: bool
    fixed_mass_schur_complement_psd: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.log_partition_covariance_psd
            and self.scalar_density_constraint
            and self.normalized_fixed_mass_hessian_identified
            and self.energy_whitening_isometry_certified
            and self.mass_susceptibility_positive
            and self.fixed_mass_schur_complement_psd
            and self.status == "chapter6_fixed_mass_response_psd"
        )


def evaluate_chapter6_fixed_mass_response_psd_theorem(
    *,
    normalized_fixed_mass_hessian_identified: bool,
    energy_whitening_isometry_certified: bool,
    mass_susceptibility_positive: bool,
) -> Chapter6FixedMassResponsePSDTheorem:
    """Apply the covariance Schur-complement PSD identity."""

    identified = _boolean(
        normalized_fixed_mass_hessian_identified,
        "normalized_fixed_mass_hessian_identified",
    )
    whitened = _boolean(
        energy_whitening_isometry_certified,
        "energy_whitening_isometry_certified",
    )
    positive = _boolean(
        mass_susceptibility_positive,
        "mass_susceptibility_positive",
    )
    schur = bool(identified and whitened and positive)
    return Chapter6FixedMassResponsePSDTheorem(
        log_partition_covariance_psd=True,
        scalar_density_constraint=True,
        normalized_fixed_mass_hessian_identified=identified,
        energy_whitening_isometry_certified=whitened,
        mass_susceptibility_positive=positive,
        fixed_mass_schur_complement_psd=schur,
        status=(
            "chapter6_fixed_mass_response_psd"
            if schur
            else "chapter6_fixed_mass_response_psd_open"
        ),
    )


@dataclass(frozen=True)
class Chapter6WLCFiniteBandModalResponse:
    """Uniform response data for one whitened finite-band mode."""

    degree: int
    diagonal_response_upper: float
    low_cross_component_uppers: tuple[float, ...]
    modal_response_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.degree in CHAPTER6_FINITE_BAND_DEGREES
            and self.diagonal_response_upper >= 0.0
            and len(self.low_cross_component_uppers) == 4
            and all(
                math.isfinite(value) and value >= 0.0
                for value in self.low_cross_component_uppers
            )
            and self.modal_response_enclosed
            and self.status
            == "chapter6_finite_band_modal_response_enclosed"
        )


@dataclass(frozen=True)
class Chapter6WLCFiniteBandSourceResponse:
    """Zero-high-base finite L200 source assessment.

    The recorded tail and exterior values are diagnostics and never enter the
    finite L200 closure gates.
    """

    finite_band_degrees: tuple[int, ...]
    modal_record_count: int
    low_response_upper: float
    finite_band_diagonal_response_upper: float
    tail_response_upper: float
    combined_high_response_upper: float
    direct_modal_cross_diagnostic_upper: float
    finite_band_cross_response_upper: float
    exterior_cross_upper: float
    combined_cross_response_upper: float
    low_residual_upper: float
    high_residual_upper: float
    low_coordinate_radius: float
    high_working_radius: float
    schur_determinant_lower: float
    spectral_radius_upper: float
    low_correction_upper: float
    high_correction_upper: float
    exact_modal_degree_cover: bool
    same_operator_response_certified: bool
    low_residual_energy_norm_certified: bool
    fixed_mass_response_psd_certified: bool
    positive_response_trace_bound_certified: bool
    orthogonal_cross_combination_certified: bool
    finite_band_diagonal_certified: bool
    finite_band_cross_certified: bool
    finite_band_cross_taylor_certified: bool
    finite_l200_response_certified: bool
    finite_l200_linear_schur_certified: bool
    finite_l200_nonlinear_source_certified: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.finite_band_degrees == CHAPTER6_FINITE_BAND_DEGREES
            and self.modal_record_count == len(CHAPTER6_FINITE_BAND_DEGREES)
            and self.exact_modal_degree_cover
            and self.same_operator_response_certified
            and self.low_residual_energy_norm_certified
            and self.fixed_mass_response_psd_certified
            and self.positive_response_trace_bound_certified
            and self.orthogonal_cross_combination_certified
            and self.finite_band_diagonal_certified
            and self.finite_band_cross_certified
            and self.finite_band_cross_taylor_certified
            and self.finite_l200_response_certified
            and self.finite_l200_linear_schur_certified
            and not self.finite_l200_nonlinear_source_certified
            and not self.nonzero_p10_base
            and not self.nonzero_p12_plus_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_l200_finite_linear_response_closed"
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
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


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


def _outward_sum(values: tuple[float, ...]) -> float:
    return math.nextafter(math.fsum(values), math.inf)


def _outward_l2(values: tuple[float, ...]) -> float:
    squares = tuple(math.nextafter(value * value, math.inf) for value in values)
    return math.nextafter(math.sqrt(_outward_sum(squares)), math.inf)


def _validated_modal_responses(
    modal_responses: object,
) -> tuple[Chapter6WLCFiniteBandModalResponse, ...]:
    if isinstance(modal_responses, (str, bytes)):
        raise TypeError("modal_responses must be a sequence")
    try:
        rows = tuple(modal_responses)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("modal_responses must be a sequence") from error
    if any(
        not isinstance(row, Chapter6WLCFiniteBandModalResponse)
        for row in rows
    ):
        raise TypeError("every modal response must have the modal row type")
    degrees = tuple(row.degree for row in rows)
    if degrees != CHAPTER6_FINITE_BAND_DEGREES:
        raise ValueError(
            "modal response degree keys must equal P10 through P240 exactly"
        )
    if any(not row.closed for row in rows):
        raise ValueError("every modal response must be enclosed")
    return rows


def evaluate_chapter6_wlc_finite_band_source_response(
    *,
    modal_responses: object,
    low_response_upper: float,
    tail_response_upper: float,
    low_residual_upper: float,
    high_residual_upper: float,
    low_coordinate_radius: float,
    high_working_radius: float,
    exterior_cross_upper: float,
    finite_band_cross_taylor_upper: float,
    finite_band_cross_taylor_certified: bool,
    fixed_mass_response_psd_certified: bool,
    small_box_response_certified: bool,
    exterior_cross_certified: bool,
    tail_response_certified: bool,
    same_operator_response_certified: bool,
    low_residual_energy_norm_certified: bool,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCFiniteBandSourceResponse:
    """Aggregate modal certificates into a fail-closed finite L200 budget."""

    rows = _validated_modal_responses(modal_responses)
    low = _nonnegative_real(low_response_upper, "low_response_upper")
    tail = _nonnegative_real(tail_response_upper, "tail_response_upper")
    low_residual = _nonnegative_real(
        low_residual_upper,
        "low_residual_upper",
    )
    high_residual = _positive_real(
        high_residual_upper,
        "high_residual_upper",
    )
    low_radius = _positive_real(
        low_coordinate_radius,
        "low_coordinate_radius",
    )
    high_radius = _positive_real(high_working_radius, "high_working_radius")
    exterior = _nonnegative_real(
        exterior_cross_upper,
        "exterior_cross_upper",
    )
    taylor_cross = _nonnegative_real(
        finite_band_cross_taylor_upper,
        "finite_band_cross_taylor_upper",
    )
    taylor_cross_closed = _boolean(
        finite_band_cross_taylor_certified,
        "finite_band_cross_taylor_certified",
    )
    fixed_mass_psd = _boolean(
        fixed_mass_response_psd_certified,
        "fixed_mass_response_psd_certified",
    )
    small_box = _boolean(
        small_box_response_certified,
        "small_box_response_certified",
    )
    exterior_closed = _boolean(
        exterior_cross_certified,
        "exterior_cross_certified",
    )
    tail_closed = _boolean(
        tail_response_certified,
        "tail_response_certified",
    )
    same_operator = _boolean(
        same_operator_response_certified,
        "same_operator_response_certified",
    )
    low_residual_closed = _boolean(
        low_residual_energy_norm_certified,
        "low_residual_energy_norm_certified",
    )
    authoritative = _boolean(
        authoritative_source_evaluated,
        "authoritative_source_evaluated",
    )
    if low >= 1.0:
        raise ValueError("the L200 low response must be strictly below one")

    finite_diagonal = _outward_sum(
        tuple(row.diagonal_response_upper for row in rows)
    )
    direct_modal_cross = _outward_l2(
        tuple(
            component
            for row in rows
            for component in row.low_cross_component_uppers
        )
    )
    finite_cross = taylor_cross
    combined_high = finite_diagonal
    combined_cross = finite_cross

    determinant_lower = -math.inf
    spectral_upper = math.inf
    low_correction = math.inf
    high_correction = math.inf
    schur_arithmetic_available = bool(
        combined_high < 1.0 and math.isfinite(combined_cross)
    )
    if schur_arithmetic_available:
        with localcontext() as context:
            context.prec = 100
            context.rounding = ROUND_FLOOR
            one = Decimal(1)
            low_decimal = Decimal.from_float(low)
            high_decimal = Decimal.from_float(combined_high)
            cross_decimal = Decimal.from_float(combined_cross)
            determinant_decimal = (
                (one - low_decimal) * (one - high_decimal)
                - cross_decimal**2
            )
            if determinant_decimal > 0:
                determinant_lower = _float_lower(determinant_decimal)
                context.rounding = ROUND_CEILING
                low_residual_decimal = Decimal.from_float(low_residual)
                high_residual_decimal = Decimal.from_float(high_residual)
                low_correction = _float_upper(
                    (
                        (one - high_decimal) * low_residual_decimal
                        + cross_decimal * high_residual_decimal
                    )
                    / determinant_decimal
                )
                high_correction = _float_upper(
                    (
                        cross_decimal * low_residual_decimal
                        + (one - low_decimal) * high_residual_decimal
                    )
                    / determinant_decimal
                )
                discriminant = (
                    (low_decimal - high_decimal) ** 2
                    + Decimal(4) * cross_decimal**2
                )
                spectral_upper = _float_upper(
                    (
                        low_decimal
                        + high_decimal
                        + discriminant.sqrt()
                    )
                    / Decimal(2)
                )

    response_prerequisites = bool(
        small_box
        and same_operator
        and authoritative
    )
    finite_diagonal_closed = bool(
        response_prerequisites
        and fixed_mass_psd
        and finite_diagonal < 1.0
    )
    finite_cross_closed = bool(
        response_prerequisites
        and taylor_cross_closed
        and math.isfinite(finite_cross)
    )
    finite_response = bool(
        finite_diagonal_closed and finite_cross_closed
    )
    linear_schur = bool(
        finite_response
        and low_residual_closed
        and determinant_lower > 0.0
        and spectral_upper < 1.0
        and low_correction <= low_radius
        and high_correction <= high_radius
    )
    return Chapter6WLCFiniteBandSourceResponse(
        finite_band_degrees=tuple(row.degree for row in rows),
        modal_record_count=len(rows),
        low_response_upper=low,
        finite_band_diagonal_response_upper=finite_diagonal,
        tail_response_upper=tail,
        combined_high_response_upper=combined_high,
        direct_modal_cross_diagnostic_upper=direct_modal_cross,
        finite_band_cross_response_upper=finite_cross,
        exterior_cross_upper=exterior,
        combined_cross_response_upper=combined_cross,
        low_residual_upper=low_residual,
        high_residual_upper=high_residual,
        low_coordinate_radius=low_radius,
        high_working_radius=high_radius,
        schur_determinant_lower=determinant_lower,
        spectral_radius_upper=spectral_upper,
        low_correction_upper=low_correction,
        high_correction_upper=high_correction,
        exact_modal_degree_cover=True,
        same_operator_response_certified=same_operator,
        low_residual_energy_norm_certified=low_residual_closed,
        fixed_mass_response_psd_certified=fixed_mass_psd,
        positive_response_trace_bound_certified=bool(
            response_prerequisites and fixed_mass_psd
        ),
        orthogonal_cross_combination_certified=response_prerequisites,
        finite_band_diagonal_certified=finite_diagonal_closed,
        finite_band_cross_certified=finite_cross_closed,
        finite_band_cross_taylor_certified=bool(
            response_prerequisites and taylor_cross_closed
        ),
        finite_l200_response_certified=finite_response,
        finite_l200_linear_schur_certified=linear_schur,
        finite_l200_nonlinear_source_certified=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_l200_finite_linear_response_closed"
            if linear_schur
            else "chapter6_l200_finite_linear_response_open"
        ),
    )

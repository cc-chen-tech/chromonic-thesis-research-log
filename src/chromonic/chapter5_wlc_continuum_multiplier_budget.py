"""Fail-closed precision budget for the continuous Chapter 5 multiplier.

The continuum source theorem encloses a stationary angular field in a
two-block interaction-energy ball.  This module asks a narrower question:
is that source enclosure already sharp enough to keep the corresponding mass
multiplier inside the finite P20 coexistence root box?

It deliberately does not certify a density-parameterized multiplier or any
thermodynamic row.  Its purpose is to quantify the remaining source-tail
accuracy requirement before a joint coexistence Krawczyk calculation is
attempted.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCContinuumMultiplierPrecisionBudget:
    """Audited center-source multiplier accuracy budget."""

    source_lambda: float
    finite_lambda_interval: tuple[float, float]
    available_lambda_slack: float
    source_majorant_matrix: np.ndarray
    source_preconditioned_residual: tuple[float, float]
    proposed_source_radii: tuple[float, float]
    inverse_contraction_majorant: np.ndarray
    current_displacement_upper: tuple[float, float]
    low_multiplier_lipschitz: float
    high_generator_lipschitz: float
    current_multiplier_error_upper: float
    current_high_residual: float
    high_residual_ceiling_lower: float
    certified_bound_reduction_factor: float
    majorant_spectral_radius_upper: float
    source_displacement_inside_certified_ball: bool
    multiplier_precision_sufficient: bool
    density_parameterized_multiplier_transfer: bool
    thermodynamic_tail_transfer: bool
    audited: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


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


def _pair(
    value: object,
    name: str,
    *,
    positive: bool,
) -> tuple[float, float]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must contain two real scalars")
    try:
        raw = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must contain two real scalars") from error
    if len(raw) != 2:
        raise ValueError(f"{name} must contain two real scalars")
    validator = _positive if positive else _nonnegative
    return (
        validator(raw[0], f"{name}[0]"),
        validator(raw[1], f"{name}[1]"),
    )


def _fraction_upper(value: Fraction) -> float:
    result = float(value)
    if Fraction.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    return math.nextafter(result, math.inf)


def _fraction_lower(value: Fraction) -> float:
    result = float(value)
    if Fraction.from_float(result) > value:
        result = math.nextafter(result, -math.inf)
    return math.nextafter(result, -math.inf)


def evaluate_chapter5_wlc_continuum_multiplier_precision_budget(
    *,
    source_lambda: float,
    finite_lambda_interval: tuple[float, float],
    source_majorant_matrix: object,
    source_preconditioned_residual: object,
    proposed_source_radii: object,
    low_multiplier_lipschitz: float,
    high_generator_lipschitz: float,
) -> Chapter5WLCContinuumMultiplierPrecisionBudget:
    """Compare a two-block source enclosure with the P20 multiplier slack.

    For the preconditioned fixed-point displacement ``r`` the certified
    positive majorant gives

    ``r <= y + M r``.

    If the Perron root of ``M`` is below one, positivity implies

    ``r <= (I-M)^(-1) y``.

    The low block consumes a direct, uniform mass-multiplier derivative
    bound.  For the unresolved high block, a generator perturbation of
    operator norm ``epsilon`` moves the scalar mass multiplier by at most
    ``epsilon``.  The supplied constants therefore give

    ``|delta lambda| <= C_L r_L + C_H r_H``.

    Solving the same inequality for the high residual produces a certified
    residual ceiling sufficient for the center multiplier to remain in the
    finite root interval.  Density variation, free energy, and pressure are
    intentionally absent and their gates remain false.
    """

    multiplier = _finite(source_lambda, "source_lambda")
    if (
        not isinstance(finite_lambda_interval, tuple)
        or len(finite_lambda_interval) != 2
    ):
        raise TypeError("finite_lambda_interval must be a two-tuple")
    lower = _finite(finite_lambda_interval[0], "finite_lambda_interval[0]")
    upper = _finite(finite_lambda_interval[1], "finite_lambda_interval[1]")
    if not lower < multiplier < upper:
        raise ValueError(
            "source_lambda must lie strictly inside finite_lambda_interval"
        )

    majorant = np.asarray(source_majorant_matrix, dtype=float)
    if (
        majorant.shape != (2, 2)
        or np.any(~np.isfinite(majorant))
        or np.any(majorant < 0.0)
    ):
        raise ValueError(
            "source_majorant_matrix must be a finite nonnegative 2x2 matrix"
        )
    residual = _pair(
        source_preconditioned_residual,
        "source_preconditioned_residual",
        positive=False,
    )
    radii = _pair(
        proposed_source_radii,
        "proposed_source_radii",
        positive=True,
    )
    low_lipschitz = _positive(
        low_multiplier_lipschitz,
        "low_multiplier_lipschitz",
    )
    high_lipschitz = _positive(
        high_generator_lipschitz,
        "high_generator_lipschitz",
    )

    m00, m01, m10, m11 = (
        Fraction.from_float(float(value)) for value in majorant.ravel()
    )
    one = Fraction(1)
    determinant = (one - m00) * (one - m11) - m01 * m10
    spectral = 0.5 * (
        float(majorant[0, 0] + majorant[1, 1])
        + math.sqrt(
            float(majorant[0, 0] - majorant[1, 1]) ** 2
            + 4.0 * float(majorant[0, 1] * majorant[1, 0])
        )
    )
    spectral_upper = math.nextafter(spectral, math.inf)
    if (
        determinant <= 0
        or m00 >= one
        or m11 >= one
        or spectral_upper >= 1.0
    ):
        raise ValueError("source_majorant_matrix must be a positive contraction")

    inverse_fraction = (
        ((one - m11) / determinant, m01 / determinant),
        (m10 / determinant, (one - m00) / determinant),
    )
    inverse = np.asarray(
        [
            [_fraction_upper(value) for value in row]
            for row in inverse_fraction
        ],
        dtype=float,
    )
    y0, y1 = (Fraction.from_float(value) for value in residual)
    r0 = inverse_fraction[0][0] * y0 + inverse_fraction[0][1] * y1
    r1 = inverse_fraction[1][0] * y0 + inverse_fraction[1][1] * y1
    displacement = (_fraction_upper(r0), _fraction_upper(r1))
    inside = bool(
        displacement[0] <= radii[0] and displacement[1] <= radii[1]
    )
    if not inside:
        raise ValueError(
            "Neumann displacement bound leaves the certified source ball"
        )

    c0 = Fraction.from_float(low_lipschitz)
    c1 = Fraction.from_float(high_lipschitz)
    multiplier_error = c0 * r0 + c1 * r1
    multiplier_error_upper = _fraction_upper(multiplier_error)
    slack_fraction = min(
        Fraction.from_float(multiplier) - Fraction.from_float(lower),
        Fraction.from_float(upper) - Fraction.from_float(multiplier),
    )
    slack_lower = _fraction_lower(slack_fraction)
    constant_error = (
        c0 * inverse_fraction[0][0] * y0
        + c1 * inverse_fraction[1][0] * y0
    )
    high_error_coefficient = (
        c0 * inverse_fraction[0][1]
        + c1 * inverse_fraction[1][1]
    )
    remaining = slack_fraction - constant_error
    ceiling_fraction = (
        remaining / high_error_coefficient
        if remaining > 0 and high_error_coefficient > 0
        else Fraction(0)
    )
    ceiling_lower = (
        max(0.0, _fraction_lower(ceiling_fraction))
        if ceiling_fraction > 0
        else 0.0
    )
    reduction = (
        _fraction_upper(y1 / ceiling_fraction)
        if y1 > 0 and ceiling_fraction > 0
        else (0.0 if y1 == 0 else math.inf)
    )
    sufficient = bool(multiplier_error_upper < slack_lower)
    status = (
        "chapter5_wlc_continuum_multiplier_budget_sufficient"
        if sufficient
        else "chapter5_wlc_continuum_multiplier_budget_insufficient"
    )
    return Chapter5WLCContinuumMultiplierPrecisionBudget(
        source_lambda=multiplier,
        finite_lambda_interval=(lower, upper),
        available_lambda_slack=slack_lower,
        source_majorant_matrix=_readonly(majorant),
        source_preconditioned_residual=residual,
        proposed_source_radii=radii,
        inverse_contraction_majorant=_readonly(inverse),
        current_displacement_upper=displacement,
        low_multiplier_lipschitz=low_lipschitz,
        high_generator_lipschitz=high_lipschitz,
        current_multiplier_error_upper=multiplier_error_upper,
        current_high_residual=residual[1],
        high_residual_ceiling_lower=ceiling_lower,
        certified_bound_reduction_factor=reduction,
        majorant_spectral_radius_upper=spectral_upper,
        source_displacement_inside_certified_ball=inside,
        multiplier_precision_sufficient=sufficient,
        density_parameterized_multiplier_transfer=False,
        thermodynamic_tail_transfer=False,
        audited=True,
        status=status,
    )

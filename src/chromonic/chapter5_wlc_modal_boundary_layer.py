"""Axisymmetric even-Legendre heat-kernel resolution for the WLC boundary layer.

This module certifies the leading axisymmetric angular-resolution law only.  It
does not establish full-S2 convergence or a nonlinear binodal error bound.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import (
    Context,
    Decimal,
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
)
import math
from numbers import Integral

import numpy as np

from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
    solve_chapter5_wlc_rigid_binodal_asymptote,
)

__all__ = [
    "Chapter5WLCModalBoundaryLayer",
    "Chapter5WLCModalDegreeCertificate",
    "Chapter5WLCModalDegreeScaling",
    "Chapter5WLCModalScheduleComparison",
    "Chapter5WLCModalSchedulePoint",
    "Chapter5WLCModalSquaredL2Fraction",
    "certify_chapter5_wlc_modal_degree",
    "compare_chapter5_wlc_modal_schedule",
    "continuous_chapter5_wlc_modal_degree",
    "evaluate_chapter5_wlc_modal_degree_scaling",
    "evaluate_chapter5_wlc_modal_squared_l2_fraction",
]

_INTERVAL_DECIMAL_PRECISION = 60
_DECIMAL_ZERO = Decimal(0)
_DECIMAL_ONE = Decimal(1)
_DECIMAL_TWO = Decimal(2)
_DECIMAL_INFINITY = Decimal("Infinity")


def _finite_positive(value: float, name: str) -> float:
    """Normalize one finite positive scalar control."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and positive")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


def _nonnegative_even_degree(value: int, name: str) -> int:
    """Require an exactly representable even Legendre degree."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative even integer")
    degree = int(value)
    if degree < 0 or degree % 2 or degree > np.iinfo(np.int64).max:
        raise ValueError(f"{name} must be a nonnegative even integer")
    return degree


def _positive_integer(value: int, name: str) -> int:
    """Require a positive integer work bound."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return normalized


def _squared_l2_fraction_tolerance(value: float, name: str) -> float:
    """Require a finite omitted squared-L2 fraction tolerance in ``(0, 1)``."""

    tolerance = _finite_positive(value, name)
    if tolerance >= 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1)")
    return tolerance


@dataclass(frozen=True)
class Chapter5WLCModalBoundaryLayer:
    """One axisymmetric even-Legendre heat-kernel state at fixed persistence."""

    persistence_length: float
    localization_parameter: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "persistence_length",
            _finite_positive(self.persistence_length, "persistence_length"),
        )
        object.__setattr__(
            self,
            "localization_parameter",
            _finite_positive(
                self.localization_parameter,
                "localization_parameter",
            ),
        )

    def heat_kernel_coefficient(self, degree: int) -> float:
        """Return the even-Legendre heat-kernel moment ``S_l``."""

        degree = _nonnegative_even_degree(degree, "degree")
        exponent = -0.25 * float(degree) * float(degree + 1)
        exponent /= self.localization_parameter
        return math.exp(exponent)


@dataclass(frozen=True)
class Chapter5WLCModalSquaredL2Fraction:
    """Outward interval for one omitted even-Legendre squared-L2 fraction.

    ``relative_omitted_squared_l2_fraction`` is the omitted squared-L2 weight
    estimate divided by the total estimate.  Certification uses the Decimal
    lower/upper fields, whose square roots bound the relative L2 error.
    ``remaining_squared_l2_weight_bound`` is an outward upper projection of the
    unaccumulated positive weight.  Float-space values can underflow while the
    Decimal interval and finite log bounds retain the certificate.
    """

    persistence_length: float
    localization_parameter: float
    maximum_degree: int
    total_squared_l2_weight: float
    omitted_squared_l2_weight: float
    relative_omitted_squared_l2_fraction: float
    log_total_squared_l2_weight: float
    log_omitted_squared_l2_weight: float
    log_relative_omitted_squared_l2_fraction: float
    remaining_squared_l2_weight_bound: float
    log_remaining_squared_l2_weight_bound: float
    finite_total_squared_l2_weight_lower: Decimal
    finite_total_squared_l2_weight_upper: Decimal
    finite_omitted_squared_l2_weight_lower: Decimal
    finite_omitted_squared_l2_weight_upper: Decimal
    remaining_squared_l2_weight_upper: Decimal
    certified_lower_relative_omitted_squared_l2_fraction: Decimal
    certified_upper_relative_omitted_squared_l2_fraction: Decimal
    log_certified_lower_relative_omitted_squared_l2_fraction: float
    log_certified_upper_relative_omitted_squared_l2_fraction: float
    interval_decimal_precision: int
    terms_evaluated: int
    converged: bool


@dataclass(frozen=True)
class Chapter5WLCModalDegreeCertificate:
    """Exact minimal even cutoff certified by a squared-L2 fraction bound."""

    boundary_layer: Chapter5WLCModalBoundaryLayer
    squared_l2_fraction_tolerance: float
    continuous_degree: float
    required_degree: int
    squared_l2_fraction: Chapter5WLCModalSquaredL2Fraction
    log_certified_relative_omitted_squared_l2_fraction: float
    previous_squared_l2_fraction: Chapter5WLCModalSquaredL2Fraction | None
    previous_log_relative_omitted_squared_l2_fraction: float | None
    previous_log_certified_relative_omitted_squared_l2_fraction: float | None


@dataclass(frozen=True)
class Chapter5WLCModalDegreeScaling:
    """Parameter-free rigid-binodal composition of the modal cutoff law."""

    asymptote: Chapter5WLCRigidBinodalAsymptote
    certificate: Chapter5WLCModalDegreeCertificate
    continuous_degree_amplitude: float

    @property
    def persistence_length(self) -> float:
        """Return the persistence length of the certified boundary layer."""

        return self.certificate.boundary_layer.persistence_length

    @property
    def localization_parameter(self) -> float:
        """Return ``A_alpha l_p^(4/5)`` from the rigid asymptote."""

        return self.certificate.boundary_layer.localization_parameter

    @property
    def continuous_degree(self) -> float:
        """Return the continuous leading cutoff law at this persistence."""

        return self.certificate.continuous_degree

    @property
    def required_degree(self) -> int:
        """Return the exact certified minimal even cutoff."""

        return self.certificate.required_degree


@dataclass(frozen=True)
class Chapter5WLCModalSchedulePoint:
    """One independent continuation degree compared with the heat-kernel law.

    The prescribed degree is an observable-convergence benchmark.  It is never
    used to determine the rigid-binodal amplitude or the analytic cutoff.
    """

    persistence_length: float
    required_degree: int
    prescribed_degree: int
    safety_ratio: float
    achieved_squared_l2_fraction: Chapter5WLCModalSquaredL2Fraction
    achieved_certified_upper_relative_omitted_squared_l2_fraction: float
    achieved_log_certified_upper_relative_omitted_squared_l2_fraction: float
    status: str

    @property
    def covered(self) -> bool:
        """Return whether the certified upper bound covers the target."""

        return self.status == "covered"


@dataclass(frozen=True)
class Chapter5WLCModalScheduleComparison:
    """Coverage verdict for independently prescribed axisymmetric cutoffs."""

    squared_l2_fraction_tolerance: float
    points: tuple[Chapter5WLCModalSchedulePoint, ...]

    @property
    def converged(self) -> bool:
        """Return whether every prescribed-cutoff squared-L2 sum converged."""

        return all(point.achieved_squared_l2_fraction.converged for point in self.points)

    @property
    def resolved(self) -> bool:
        """Return whether every point has a numerical coverage verdict."""

        return all(point.status != "unresolved" for point in self.points)

    @property
    def covered(self) -> bool:
        """Return whether every resolved prescribed cutoff covers the law."""

        return self.resolved and all(point.covered for point in self.points)


def _decimal_context(rounding: str) -> Context:
    """Create one local wide-range context for interval arithmetic."""

    return Context(
        prec=_INTERVAL_DECIMAL_PRECISION,
        rounding=rounding,
        Emax=MAX_EMAX,
        Emin=MIN_EMIN,
        clamp=0,
    )


def _decimal_contexts() -> tuple[Context, Context, Context]:
    """Return independent lower, upper, and correctly-rounded contexts."""

    return (
        _decimal_context(ROUND_FLOOR),
        _decimal_context(ROUND_CEILING),
        _decimal_context(ROUND_HALF_EVEN),
    )


def _decimal_to_float_upper(value: Decimal) -> float:
    """Project a nonnegative Decimal upper bound outward to binary64."""

    if value.is_infinite():
        return math.inf
    projected = float(value)
    if math.isinf(projected):
        return projected
    if Decimal.from_float(projected) < value:
        projected = math.nextafter(projected, math.inf)
    return projected


def _decimal_log_float(
    value: Decimal,
    nearest_context: Context,
    *,
    upper: bool,
) -> float:
    """Project ``log(value)`` outward while retaining extreme Decimal range."""

    if value.is_zero():
        return -math.inf
    if value.is_infinite():
        return math.inf
    projected = float(nearest_context.ln(value))
    direction = math.inf if upper else -math.inf
    return math.nextafter(projected, direction)


def _decimal_exp_interval(
    exponent_lower: Decimal,
    exponent_upper: Decimal,
    lower_context: Context,
    upper_context: Context,
    nearest_context: Context,
) -> tuple[Decimal, Decimal]:
    """Enclose ``exp(x)`` using correctly rounded Decimal values plus one ulp.

    ``Decimal.exp`` is correctly rounded with round-to-nearest.  Taking the
    adjacent representable value on each side therefore encloses the exact
    transcendental value, including when the nearest result underflows to zero.
    """

    lower_nearest = nearest_context.exp(exponent_lower)
    upper_nearest = nearest_context.exp(exponent_upper)
    lower = max(_DECIMAL_ZERO, lower_context.next_minus(lower_nearest))
    upper = upper_context.next_plus(upper_nearest)
    return lower, upper


def _decay_exponent_interval(
    numerator: int,
    alpha_lower: Decimal,
    alpha_upper: Decimal,
    lower_context: Context,
    upper_context: Context,
) -> tuple[Decimal, Decimal]:
    """Enclose ``-numerator/(2 alpha)`` for positive interval ``alpha``."""

    numerator_decimal = Decimal(numerator)
    denominator_lower = lower_context.multiply(_DECIMAL_TWO, alpha_lower)
    denominator_upper = upper_context.multiply(_DECIMAL_TWO, alpha_upper)
    magnitude_lower = lower_context.divide(
        numerator_decimal,
        denominator_upper,
    )
    magnitude_upper = upper_context.divide(
        numerator_decimal,
        denominator_lower,
    )
    return magnitude_upper.copy_negate(), magnitude_lower.copy_negate()


def _squared_l2_weight_interval(
    degree: int,
    alpha_lower: Decimal,
    alpha_upper: Decimal,
    lower_context: Context,
    upper_context: Context,
    nearest_context: Context,
) -> tuple[Decimal, Decimal]:
    """Enclose ``(2l+1) exp[-l(l+1)/(2 alpha)]``."""

    if degree == 0:
        return _DECIMAL_ONE, _DECIMAL_ONE
    exponent_lower, exponent_upper = _decay_exponent_interval(
        degree * (degree + 1),
        alpha_lower,
        alpha_upper,
        lower_context,
        upper_context,
    )
    exponential_lower, exponential_upper = _decimal_exp_interval(
        exponent_lower,
        exponent_upper,
        lower_context,
        upper_context,
        nearest_context,
    )
    coefficient = Decimal(2 * degree + 1)
    return (
        lower_context.multiply(coefficient, exponential_lower),
        upper_context.multiply(coefficient, exponential_upper),
    )


def _successive_squared_l2_weight_ratio_interval(
    degree: int,
    alpha_lower: Decimal,
    alpha_upper: Decimal,
    lower_context: Context,
    upper_context: Context,
    nearest_context: Context,
) -> tuple[Decimal, Decimal]:
    """Enclose the adjacent-even squared-L2 weight ratio.

    With ``w_l=(2l+1) exp[-l(l+1)/(2 alpha)]``,
    ``log(w_(l+2)/w_l)=log((2l+5)/(2l+1))-(4l+6)/(2 alpha)``.
    Its continuous derivative is
    ``2/(2l+5)-2/(2l+1)-2/alpha < 0`` for positive ``alpha``.  The ratio
    therefore decreases with even ``l``.
    """

    exponent_lower, exponent_upper = _decay_exponent_interval(
        4 * degree + 6,
        alpha_lower,
        alpha_upper,
        lower_context,
        upper_context,
    )
    exponential_lower, exponential_upper = _decimal_exp_interval(
        exponent_lower,
        exponent_upper,
        lower_context,
        upper_context,
        nearest_context,
    )
    numerator = Decimal(2 * degree + 5)
    denominator = Decimal(2 * degree + 1)
    rational_lower = lower_context.divide(numerator, denominator)
    rational_upper = upper_context.divide(numerator, denominator)
    return (
        lower_context.multiply(rational_lower, exponential_lower),
        upper_context.multiply(rational_upper, exponential_upper),
    )


def _remaining_squared_l2_weight_upper_bound(
    degree: int,
    weight_upper: Decimal,
    alpha_lower: Decimal,
    alpha_upper: Decimal,
    lower_context: Context,
    upper_context: Context,
    nearest_context: Context,
) -> Decimal:
    """Bound the unaccumulated squared-L2 weight by a geometric series.

    The preceding derivative proof makes every later adjacent-even ratio at
    most the current ratio.  If that ratio is below one, the remaining weight
    is bounded by ``w_l r_l / (1-r_l)``.
    """

    _, ratio_upper = _successive_squared_l2_weight_ratio_interval(
        degree,
        alpha_lower,
        alpha_upper,
        lower_context,
        upper_context,
        nearest_context,
    )
    if ratio_upper >= _DECIMAL_ONE:
        return _DECIMAL_INFINITY
    denominator_lower = lower_context.subtract(_DECIMAL_ONE, ratio_upper)
    if denominator_lower <= _DECIMAL_ZERO:
        return _DECIMAL_INFINITY
    numerator_upper = upper_context.multiply(weight_upper, ratio_upper)
    return upper_context.divide(numerator_upper, denominator_lower)


def _squared_l2_fraction_certificate(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    cutoff: int,
    total_lower: Decimal,
    total_upper: Decimal,
    omitted_lower: Decimal,
    omitted_upper: Decimal,
    remainder_upper: Decimal,
    terms_evaluated: int,
    converged: bool,
    lower_context: Context,
    upper_context: Context,
    nearest_context: Context,
) -> Chapter5WLCModalSquaredL2Fraction:
    """Project a complete squared-L2 fraction certificate into immutable state."""

    denominator_upper = upper_context.add(total_upper, remainder_upper)
    numerator_upper = upper_context.add(omitted_upper, remainder_upper)
    if denominator_upper.is_infinite():
        certified_lower = _DECIMAL_ZERO
    else:
        certified_lower = lower_context.divide(omitted_lower, denominator_upper)
    certified_upper = min(
        _DECIMAL_ONE,
        upper_context.divide(numerator_upper, total_lower),
    )

    total_midpoint = nearest_context.divide(
        nearest_context.add(total_lower, total_upper),
        _DECIMAL_TWO,
    )
    omitted_midpoint = nearest_context.divide(
        nearest_context.add(omitted_lower, omitted_upper),
        _DECIMAL_TWO,
    )
    relative_midpoint = nearest_context.divide(omitted_midpoint, total_midpoint)
    log_total = _decimal_log_float(total_midpoint, nearest_context, upper=False)
    log_omitted = _decimal_log_float(omitted_midpoint, nearest_context, upper=False)
    log_relative = _decimal_log_float(relative_midpoint, nearest_context, upper=False)
    log_remainder = _decimal_log_float(remainder_upper, nearest_context, upper=True)
    return Chapter5WLCModalSquaredL2Fraction(
        persistence_length=boundary_layer.persistence_length,
        localization_parameter=boundary_layer.localization_parameter,
        maximum_degree=cutoff,
        total_squared_l2_weight=float(total_midpoint),
        omitted_squared_l2_weight=float(omitted_midpoint),
        relative_omitted_squared_l2_fraction=float(relative_midpoint),
        log_total_squared_l2_weight=log_total,
        log_omitted_squared_l2_weight=log_omitted,
        log_relative_omitted_squared_l2_fraction=log_relative,
        remaining_squared_l2_weight_bound=_decimal_to_float_upper(remainder_upper),
        log_remaining_squared_l2_weight_bound=log_remainder,
        finite_total_squared_l2_weight_lower=total_lower,
        finite_total_squared_l2_weight_upper=total_upper,
        finite_omitted_squared_l2_weight_lower=omitted_lower,
        finite_omitted_squared_l2_weight_upper=omitted_upper,
        remaining_squared_l2_weight_upper=remainder_upper,
        certified_lower_relative_omitted_squared_l2_fraction=certified_lower,
        certified_upper_relative_omitted_squared_l2_fraction=certified_upper,
        log_certified_lower_relative_omitted_squared_l2_fraction=_decimal_log_float(
            certified_lower,
            nearest_context,
            upper=False,
        ),
        log_certified_upper_relative_omitted_squared_l2_fraction=_decimal_log_float(
            certified_upper,
            nearest_context,
            upper=True,
        ),
        interval_decimal_precision=_INTERVAL_DECIMAL_PRECISION,
        terms_evaluated=terms_evaluated,
        converged=converged,
    )


def continuous_chapter5_wlc_modal_degree(
    localization_parameter: float,
    squared_l2_fraction_tolerance: float,
) -> float:
    """Return ``sqrt(2 alpha log(1 / eta))`` without cutoff fitting.

    Here ``eta`` is an omitted squared-L2 fraction tolerance.  For a desired
    relative L2 error ``delta``, use ``eta=delta**2``; the formula becomes
    ``sqrt(4 alpha log(1 / delta))``.
    """

    alpha = _finite_positive(localization_parameter, "localization_parameter")
    tolerance = _squared_l2_fraction_tolerance(squared_l2_fraction_tolerance, "squared_l2_fraction_tolerance")
    return float(math.sqrt(-2.0 * alpha * math.log(tolerance)))


def certify_chapter5_wlc_modal_degree(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    squared_l2_fraction_tolerance: float,
    summation_absolute_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
    maximum_degree: int = 100_000,
) -> Chapter5WLCModalDegreeCertificate:
    """Certify the minimal even cutoff below a squared-L2 fraction tolerance.

    The search uses the exact positive-term certificate, including its
    unaccumulated squared-L2 weight bound.  A work-limit diagnostic is never
    interpreted as a passing squared-L2 fraction.
    """

    if not isinstance(boundary_layer, Chapter5WLCModalBoundaryLayer):
        raise ValueError("boundary_layer must be a Chapter5WLCModalBoundaryLayer")
    tolerance = _squared_l2_fraction_tolerance(squared_l2_fraction_tolerance, "squared_l2_fraction_tolerance")
    degree_limit = _nonnegative_even_degree(maximum_degree, "maximum_degree")
    tolerance_decimal = Decimal.from_float(tolerance)
    evaluated: dict[
        int,
        tuple[Chapter5WLCModalSquaredL2Fraction, Decimal, Decimal],
    ] = {}

    def squared_l2_fraction_at(
        degree: int,
    ) -> tuple[Chapter5WLCModalSquaredL2Fraction, Decimal, Decimal]:
        if degree not in evaluated:
            squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
                boundary_layer,
                maximum_degree=degree,
                summation_absolute_tolerance=summation_absolute_tolerance,
                maximum_terms=maximum_terms,
            )
            if not squared_l2_fraction.converged:
                raise ValueError(
                    "modal squared-L2 interval is unresolved because summation "
                    "work has not converged"
                )
            evaluated[degree] = (
                squared_l2_fraction,
                squared_l2_fraction.certified_lower_relative_omitted_squared_l2_fraction,
                squared_l2_fraction.certified_upper_relative_omitted_squared_l2_fraction,
            )
        return evaluated[degree]

    def squared_l2_fraction_passes(
        lower_squared_l2_fraction: Decimal,
        upper_squared_l2_fraction: Decimal,
    ) -> bool:
        if upper_squared_l2_fraction <= tolerance_decimal:
            return True
        if lower_squared_l2_fraction > tolerance_decimal:
            return False
        raise ValueError(
            "modal squared-L2 interval is unresolved at "
            f"{_INTERVAL_DECIMAL_PRECISION} decimal digits"
        )

    continuous_degree = continuous_chapter5_wlc_modal_degree(
        boundary_layer.localization_parameter,
        tolerance,
    )
    (
        zero_squared_l2_fraction,
        zero_lower_squared_l2_fraction,
        zero_upper_squared_l2_fraction,
    ) = squared_l2_fraction_at(0)
    if squared_l2_fraction_passes(
        zero_lower_squared_l2_fraction,
        zero_upper_squared_l2_fraction,
    ):
        return Chapter5WLCModalDegreeCertificate(
            boundary_layer=boundary_layer,
            squared_l2_fraction_tolerance=tolerance,
            continuous_degree=continuous_degree,
            required_degree=0,
            squared_l2_fraction=zero_squared_l2_fraction,
            log_certified_relative_omitted_squared_l2_fraction=(
                zero_squared_l2_fraction.log_certified_upper_relative_omitted_squared_l2_fraction
            ),
            previous_squared_l2_fraction=None,
            previous_log_relative_omitted_squared_l2_fraction=None,
            previous_log_certified_relative_omitted_squared_l2_fraction=None,
        )
    if degree_limit == 0:
        raise ValueError("maximum_degree does not contain a passing modal cutoff")

    lower_degree = 0
    upper_degree = 2
    while True:
        upper_degree = min(upper_degree, degree_limit)
        (
            _,
            upper_lower_squared_l2_fraction,
            upper_upper_squared_l2_fraction,
        ) = squared_l2_fraction_at(upper_degree)
        if squared_l2_fraction_passes(
            upper_lower_squared_l2_fraction,
            upper_upper_squared_l2_fraction,
        ):
            break
        lower_degree = upper_degree
        if upper_degree == degree_limit:
            raise ValueError("maximum_degree does not contain a passing modal cutoff")
        upper_degree = min(2 * upper_degree, degree_limit)

    while upper_degree - lower_degree > 2:
        midpoint = 2 * ((upper_degree // 2 + lower_degree // 2) // 2)
        (
            _,
            midpoint_lower_squared_l2_fraction,
            midpoint_upper_squared_l2_fraction,
        ) = squared_l2_fraction_at(midpoint)
        if squared_l2_fraction_passes(
            midpoint_lower_squared_l2_fraction,
            midpoint_upper_squared_l2_fraction,
        ):
            upper_degree = midpoint
        else:
            lower_degree = midpoint

    squared_l2_fraction, _, _ = squared_l2_fraction_at(upper_degree)
    (
        previous_squared_l2_fraction,
        _,
        _,
    ) = squared_l2_fraction_at(lower_degree)
    return Chapter5WLCModalDegreeCertificate(
        boundary_layer=boundary_layer,
        squared_l2_fraction_tolerance=tolerance,
        continuous_degree=continuous_degree,
        required_degree=upper_degree,
        squared_l2_fraction=squared_l2_fraction,
        log_certified_relative_omitted_squared_l2_fraction=(
            squared_l2_fraction.log_certified_upper_relative_omitted_squared_l2_fraction
        ),
        previous_squared_l2_fraction=previous_squared_l2_fraction,
        previous_log_relative_omitted_squared_l2_fraction=(
            previous_squared_l2_fraction.log_certified_lower_relative_omitted_squared_l2_fraction
        ),
        previous_log_certified_relative_omitted_squared_l2_fraction=(
            previous_squared_l2_fraction.log_certified_upper_relative_omitted_squared_l2_fraction
        ),
    )


def evaluate_chapter5_wlc_modal_degree_scaling(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    squared_l2_fraction_tolerance: float,
    summation_absolute_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
    maximum_degree: int = 100_000,
) -> Chapter5WLCModalDegreeScaling:
    """Compose the rigid asymptote with the exact axisymmetric cutoff search."""

    persistence = _finite_positive(persistence_length, "persistence_length")
    tolerance = _squared_l2_fraction_tolerance(squared_l2_fraction_tolerance, "squared_l2_fraction_tolerance")
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
    )
    boundary_layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=persistence,
        localization_parameter=(
            asymptote.localization_amplitude * persistence ** (4.0 / 5.0)
        ),
    )
    certificate = certify_chapter5_wlc_modal_degree(
        boundary_layer,
        squared_l2_fraction_tolerance=tolerance,
        summation_absolute_tolerance=summation_absolute_tolerance,
        maximum_terms=maximum_terms,
        maximum_degree=maximum_degree,
    )
    return Chapter5WLCModalDegreeScaling(
        asymptote=asymptote,
        certificate=certificate,
        continuous_degree_amplitude=float(
            math.sqrt(-2.0 * math.log(tolerance))
            * asymptote.modal_scale_amplitude
        ),
    )


def compare_chapter5_wlc_modal_schedule(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    schedule: Sequence[tuple[float, int]],
    squared_l2_fraction_tolerance: float,
    summation_absolute_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
    maximum_degree: int = 100_000,
) -> Chapter5WLCModalScheduleComparison:
    """Compare an input continuation schedule with the independent cutoff law.

    ``schedule`` is a read-only benchmark of exact-infinite continuation
    degrees.  The required degree is evaluated for each persistence length
    before comparison, with no fit or calibration against prescribed values.
    Its coverage claim is only for ``squared_l2_fraction_tolerance``.
    """

    if isinstance(schedule, (str, bytes)):
        raise ValueError("schedule must be a nonempty persistence-degree sequence")
    try:
        raw_schedule = tuple(schedule)
    except TypeError as error:
        raise ValueError(
            "schedule must be a nonempty persistence-degree sequence"
        ) from error
    if not raw_schedule:
        raise ValueError("schedule must be a nonempty persistence-degree sequence")

    normalized_schedule: list[tuple[float, int]] = []
    previous_persistence = 0.0
    for entry in raw_schedule:
        try:
            persistence_length, prescribed_degree = entry
        except (TypeError, ValueError) as error:
            raise ValueError("each schedule entry must contain persistence and degree") from error
        persistence = _finite_positive(persistence_length, "persistence_length")
        degree = _nonnegative_even_degree(
            prescribed_degree,
            "prescribed_degree",
        )
        if persistence <= previous_persistence:
            raise ValueError("schedule persistence lengths must be strictly increasing")
        normalized_schedule.append((persistence, degree))
        previous_persistence = persistence

    tolerance = _squared_l2_fraction_tolerance(squared_l2_fraction_tolerance, "squared_l2_fraction_tolerance")
    tolerance_decimal = Decimal.from_float(tolerance)
    points = []
    for persistence, prescribed_degree in normalized_schedule:
        scaling = evaluate_chapter5_wlc_modal_degree_scaling(
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence,
            squared_l2_fraction_tolerance=tolerance,
            summation_absolute_tolerance=summation_absolute_tolerance,
            maximum_terms=maximum_terms,
            maximum_degree=maximum_degree,
        )
        achieved_squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
            scaling.certificate.boundary_layer,
            maximum_degree=prescribed_degree,
            summation_absolute_tolerance=summation_absolute_tolerance,
            maximum_terms=maximum_terms,
        )
        if achieved_squared_l2_fraction.converged:
            achieved_upper_squared_l2_fraction = (
                achieved_squared_l2_fraction.certified_upper_relative_omitted_squared_l2_fraction
            )
            achieved_lower_squared_l2_fraction = (
                achieved_squared_l2_fraction.certified_lower_relative_omitted_squared_l2_fraction
            )
            achieved_log_upper_squared_l2_fraction = (
                achieved_squared_l2_fraction.log_certified_upper_relative_omitted_squared_l2_fraction
            )
        else:
            achieved_upper_squared_l2_fraction = _DECIMAL_INFINITY
            achieved_lower_squared_l2_fraction = _DECIMAL_ZERO
            achieved_log_upper_squared_l2_fraction = math.inf
        required_degree = scaling.required_degree
        if required_degree == 0:
            safety_ratio = 1.0 if prescribed_degree == 0 else math.inf
        else:
            safety_ratio = float(prescribed_degree) / float(required_degree)
        if not achieved_squared_l2_fraction.converged:
            status = "unresolved"
        elif (
            prescribed_degree >= required_degree
            and achieved_upper_squared_l2_fraction <= tolerance_decimal
        ):
            status = "covered"
        elif (
            prescribed_degree < required_degree
            or achieved_lower_squared_l2_fraction > tolerance_decimal
        ):
            status = "uncovered"
        else:
            status = "unresolved"
        points.append(
            Chapter5WLCModalSchedulePoint(
                persistence_length=persistence,
                required_degree=required_degree,
                prescribed_degree=prescribed_degree,
                safety_ratio=safety_ratio,
                achieved_squared_l2_fraction=achieved_squared_l2_fraction,
                achieved_certified_upper_relative_omitted_squared_l2_fraction=(
                    _decimal_to_float_upper(achieved_upper_squared_l2_fraction)
                ),
                achieved_log_certified_upper_relative_omitted_squared_l2_fraction=(
                    achieved_log_upper_squared_l2_fraction
                ),
                status=status,
            )
        )

    return Chapter5WLCModalScheduleComparison(
        squared_l2_fraction_tolerance=tolerance,
        points=tuple(points),
    )


def evaluate_chapter5_wlc_modal_squared_l2_fraction(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    maximum_degree: int,
    summation_absolute_tolerance: float = 1e-12,
    maximum_terms: int = 1_000_000,
) -> Chapter5WLCModalSquaredL2Fraction:
    """Enclose an axisymmetric omitted squared-L2 fraction with Decimal bounds.

    The calculation terminates only once the remaining positive sum is below
    both the absolute summation tolerance and that tolerance times the
    accumulated squared-L2 weight.  Each finite weight, finite sum, and
    geometric remainder is outward rounded at 60 decimal digits.  Correctly
    rounded Decimal exponentials are widened by one Decimal ulp.  Float and log
    fields are display projections only; threshold decisions use the Decimal
    interval.  Extreme exponents retain Decimal's wide exponent range, so a
    binary64 underflowed display zero cannot trigger convergence.  The return
    value records explicit nonconvergence when ``maximum_terms`` is insufficient.
    """

    if not isinstance(boundary_layer, Chapter5WLCModalBoundaryLayer):
        raise ValueError("boundary_layer must be a Chapter5WLCModalBoundaryLayer")
    cutoff = _nonnegative_even_degree(maximum_degree, "maximum_degree")
    tolerance = _finite_positive(summation_absolute_tolerance, "summation_absolute_tolerance")
    term_limit = _positive_integer(maximum_terms, "maximum_terms")

    lower_context, upper_context, nearest_context = _decimal_contexts()
    alpha_exact = Decimal.from_float(boundary_layer.localization_parameter)
    alpha_lower = lower_context.create_decimal(alpha_exact)
    alpha_upper = upper_context.create_decimal(alpha_exact)
    tolerance_decimal = Decimal.from_float(tolerance)
    degree = 0
    weight_lower = _DECIMAL_ONE
    weight_upper = _DECIMAL_ONE
    total_lower = _DECIMAL_ONE
    total_upper = _DECIMAL_ONE
    omitted_lower = _DECIMAL_ZERO
    omitted_upper = _DECIMAL_ZERO
    remainder_upper = _DECIMAL_INFINITY
    terms_evaluated = 1

    while terms_evaluated < term_limit:
        degree += 2
        weight_lower, weight_upper = _squared_l2_weight_interval(
            degree,
            alpha_lower,
            alpha_upper,
            lower_context,
            upper_context,
            nearest_context,
        )
        total_lower = lower_context.add(total_lower, weight_lower)
        total_upper = upper_context.add(total_upper, weight_upper)
        if degree > cutoff:
            omitted_lower = lower_context.add(omitted_lower, weight_lower)
            omitted_upper = upper_context.add(omitted_upper, weight_upper)
        terms_evaluated += 1
        remainder_upper = _remaining_squared_l2_weight_upper_bound(
            degree,
            weight_upper,
            alpha_lower,
            alpha_upper,
            lower_context,
            upper_context,
            nearest_context,
        )
        relative_remainder_limit_lower = lower_context.multiply(
            tolerance_decimal,
            total_lower,
        )
        if (
            degree > cutoff
            and remainder_upper <= tolerance_decimal
            and remainder_upper <= relative_remainder_limit_lower
        ):
            return _squared_l2_fraction_certificate(
                boundary_layer,
                cutoff,
                total_lower,
                total_upper,
                omitted_lower,
                omitted_upper,
                remainder_upper,
                terms_evaluated,
                converged=True,
                lower_context=lower_context,
                upper_context=upper_context,
                nearest_context=nearest_context,
            )

    return _squared_l2_fraction_certificate(
        boundary_layer,
        cutoff,
        total_lower,
        total_upper,
        omitted_lower,
        omitted_upper,
        remainder_upper,
        terms_evaluated,
        converged=False,
        lower_context=lower_context,
        upper_context=upper_context,
        nearest_context=nearest_context,
    )

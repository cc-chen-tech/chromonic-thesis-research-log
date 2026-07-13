"""Axisymmetric even-Legendre heat-kernel resolution for the WLC boundary layer.

This module certifies the leading axisymmetric angular-resolution law only.  It
does not establish full-S2 convergence or a nonlinear binodal error bound.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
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

_LOG_MIN_SUBNORMAL = math.log(float(np.nextafter(0.0, 1.0)))
_LOG_MAX_FLOAT = math.log(float(np.finfo(float).max))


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
    """Log-space certificate for one omitted even-Legendre squared-L2 fraction.

    ``relative_omitted_squared_l2_fraction`` is the omitted squared-L2 weight
    divided by the total squared-L2 weight.  Its square root bounds the
    relative L2 error.  ``remaining_squared_l2_weight_bound`` bounds every
    unaccumulated positive weight after the finite sums.  Float-space weights
    can underflow to zero while the finite log fields retain the certificate.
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
    achieved_certified_relative_omitted_squared_l2_fraction: float
    achieved_log_certified_relative_omitted_squared_l2_fraction: float
    covered: bool

    @property
    def status(self) -> str:
        """Return the explicit benchmark-coverage status."""

        return "covered" if self.covered else "uncovered"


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
    def covered(self) -> bool:
        """Return whether every converged prescribed cutoff covers the law."""

        return self.converged and all(point.covered for point in self.points)


def _logaddexp(left: float, right: float) -> float:
    """Return ``log(exp(left) + exp(right))`` without float-space underflow."""

    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    largest = max(left, right)
    return largest + math.log1p(math.exp(min(left, right) - largest))


def _float_from_log(log_value: float) -> float:
    """Project a log-space positive quantity to float without false finiteness."""

    if log_value == -math.inf or log_value < _LOG_MIN_SUBNORMAL:
        return 0.0
    if log_value > _LOG_MAX_FLOAT:
        return math.inf
    return math.exp(log_value)


def _log_successive_squared_l2_weight_ratio(
    degree: int,
    localization_parameter: float,
) -> float:
    """Return the log adjacent-even squared-L2 weight ratio.

    With ``w_l=(2l+1) exp[-l(l+1)/(2 alpha)]``,
    ``log(w_(l+2)/w_l)=log((2l+5)/(2l+1))-(4l+6)/(2 alpha)``.
    Its continuous derivative is
    ``2/(2l+5)-2/(2l+1)-2/alpha < 0`` for positive ``alpha``.  The ratio
    therefore decreases with even ``l``.
    """

    return (
        math.log(float(2 * degree + 5))
        - math.log(float(2 * degree + 1))
        - float(4 * degree + 6) / (2.0 * localization_parameter)
    )


def _log_remaining_squared_l2_weight_bound(
    degree: int,
    log_term: float,
    localization_parameter: float,
) -> float:
    """Bound the unaccumulated squared-L2 weight by a geometric series.

    The preceding derivative proof makes every later adjacent-even ratio at
    most the current ratio.  If that ratio is below one, the remaining weight
    is bounded by ``w_l r_l / (1-r_l)``.
    """

    log_ratio = _log_successive_squared_l2_weight_ratio(degree, localization_parameter)
    if log_ratio >= 0.0:
        return math.inf
    return log_term + log_ratio - math.log1p(-math.exp(log_ratio))


def _squared_l2_fraction_certificate(
    boundary_layer: Chapter5WLCModalBoundaryLayer,
    cutoff: int,
    log_total: float,
    log_omitted: float,
    log_remainder: float,
    terms_evaluated: int,
    converged: bool,
) -> Chapter5WLCModalSquaredL2Fraction:
    """Project a complete squared-L2 fraction certificate into immutable state."""

    log_relative = log_omitted - log_total
    return Chapter5WLCModalSquaredL2Fraction(
        persistence_length=boundary_layer.persistence_length,
        localization_parameter=boundary_layer.localization_parameter,
        maximum_degree=cutoff,
        total_squared_l2_weight=_float_from_log(log_total),
        omitted_squared_l2_weight=_float_from_log(log_omitted),
        relative_omitted_squared_l2_fraction=_float_from_log(log_relative),
        log_total_squared_l2_weight=log_total,
        log_omitted_squared_l2_weight=log_omitted,
        log_relative_omitted_squared_l2_fraction=log_relative,
        remaining_squared_l2_weight_bound=_float_from_log(log_remainder),
        log_remaining_squared_l2_weight_bound=log_remainder,
        terms_evaluated=terms_evaluated,
        converged=converged,
    )


def _log_certified_relative_omitted_squared_l2_fraction(
    squared_l2_fraction: Chapter5WLCModalSquaredL2Fraction,
) -> float:
    """Return the log upper bound for the omitted squared-L2 fraction."""

    if not squared_l2_fraction.converged:
        raise ValueError("a converged modal squared_l2_fraction certificate is required")
    return _logaddexp(
        squared_l2_fraction.log_omitted_squared_l2_weight,
        squared_l2_fraction.log_remaining_squared_l2_weight_bound,
    ) - squared_l2_fraction.log_total_squared_l2_weight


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
    log_tolerance = math.log(tolerance)
    evaluated: dict[int, tuple[Chapter5WLCModalSquaredL2Fraction, float, float]] = {}

    def squared_l2_fraction_at(degree: int) -> tuple[Chapter5WLCModalSquaredL2Fraction, float, float]:
        if degree not in evaluated:
            squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
                boundary_layer,
                maximum_degree=degree,
                summation_absolute_tolerance=summation_absolute_tolerance,
                maximum_terms=maximum_terms,
            )
            evaluated[degree] = (
                squared_l2_fraction,
                squared_l2_fraction.log_relative_omitted_squared_l2_fraction,
                _log_certified_relative_omitted_squared_l2_fraction(squared_l2_fraction),
            )
        return evaluated[degree]

    def squared_l2_fraction_passes(
        log_lower_squared_l2_fraction: float,
        log_upper_squared_l2_fraction: float,
    ) -> bool:
        if log_upper_squared_l2_fraction <= log_tolerance:
            return True
        if log_lower_squared_l2_fraction > log_tolerance:
            return False
        raise ValueError("modal squared_l2_fraction certificate does not resolve the cutoff")

    continuous_degree = continuous_chapter5_wlc_modal_degree(
        boundary_layer.localization_parameter,
        tolerance,
    )
    (
        zero_squared_l2_fraction,
        zero_log_lower_squared_l2_fraction,
        zero_log_upper_squared_l2_fraction,
    ) = squared_l2_fraction_at(0)
    if squared_l2_fraction_passes(
        zero_log_lower_squared_l2_fraction,
        zero_log_upper_squared_l2_fraction,
    ):
        return Chapter5WLCModalDegreeCertificate(
            boundary_layer=boundary_layer,
            squared_l2_fraction_tolerance=tolerance,
            continuous_degree=continuous_degree,
            required_degree=0,
            squared_l2_fraction=zero_squared_l2_fraction,
            log_certified_relative_omitted_squared_l2_fraction=zero_log_upper_squared_l2_fraction,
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
            upper_log_lower_squared_l2_fraction,
            upper_log_upper_squared_l2_fraction,
        ) = squared_l2_fraction_at(upper_degree)
        if squared_l2_fraction_passes(
            upper_log_lower_squared_l2_fraction,
            upper_log_upper_squared_l2_fraction,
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
            midpoint_log_lower_squared_l2_fraction,
            midpoint_log_upper_squared_l2_fraction,
        ) = squared_l2_fraction_at(midpoint)
        if squared_l2_fraction_passes(
            midpoint_log_lower_squared_l2_fraction,
            midpoint_log_upper_squared_l2_fraction,
        ):
            upper_degree = midpoint
        else:
            lower_degree = midpoint

    squared_l2_fraction, _, log_squared_l2_fraction = squared_l2_fraction_at(upper_degree)
    (
        previous_squared_l2_fraction,
        previous_log_squared_l2_fraction,
        previous_log_certified_squared_l2_fraction,
    ) = squared_l2_fraction_at(lower_degree)
    return Chapter5WLCModalDegreeCertificate(
        boundary_layer=boundary_layer,
        squared_l2_fraction_tolerance=tolerance,
        continuous_degree=continuous_degree,
        required_degree=upper_degree,
        squared_l2_fraction=squared_l2_fraction,
        log_certified_relative_omitted_squared_l2_fraction=log_squared_l2_fraction,
        previous_squared_l2_fraction=previous_squared_l2_fraction,
        previous_log_relative_omitted_squared_l2_fraction=previous_log_squared_l2_fraction,
        previous_log_certified_relative_omitted_squared_l2_fraction=previous_log_certified_squared_l2_fraction,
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
    log_tolerance = math.log(tolerance)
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
            achieved_log_squared_l2_fraction = _log_certified_relative_omitted_squared_l2_fraction(
                achieved_squared_l2_fraction
            )
        else:
            achieved_log_squared_l2_fraction = math.inf
        required_degree = scaling.required_degree
        if required_degree == 0:
            safety_ratio = 1.0 if prescribed_degree == 0 else math.inf
        else:
            safety_ratio = float(prescribed_degree) / float(required_degree)
        covered = bool(
            achieved_squared_l2_fraction.converged
            and prescribed_degree >= required_degree
            and achieved_log_squared_l2_fraction <= log_tolerance
        )
        points.append(
            Chapter5WLCModalSchedulePoint(
                persistence_length=persistence,
                required_degree=required_degree,
                prescribed_degree=prescribed_degree,
                safety_ratio=safety_ratio,
                achieved_squared_l2_fraction=achieved_squared_l2_fraction,
                achieved_certified_relative_omitted_squared_l2_fraction=_float_from_log(
                    achieved_log_squared_l2_fraction
                ),
                achieved_log_certified_relative_omitted_squared_l2_fraction=achieved_log_squared_l2_fraction,
                covered=covered,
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
    """Accumulate an axisymmetric omitted squared-L2 fraction with a log bound.

    The calculation terminates only once the remaining positive sum is below
    both the absolute summation tolerance and that tolerance times the
    accumulated squared-L2 weight.  Float fields are projections of log-space
    sums, so an underflowed zero is
    representational only and cannot trigger convergence. The return value
    records an explicit non-convergence diagnostic when ``maximum_terms`` is
    insufficient for the requested controls.
    """

    if not isinstance(boundary_layer, Chapter5WLCModalBoundaryLayer):
        raise ValueError("boundary_layer must be a Chapter5WLCModalBoundaryLayer")
    cutoff = _nonnegative_even_degree(maximum_degree, "maximum_degree")
    tolerance = _finite_positive(summation_absolute_tolerance, "summation_absolute_tolerance")
    term_limit = _positive_integer(maximum_terms, "maximum_terms")

    log_tolerance = math.log(tolerance)
    degree = 0
    log_term = 0.0
    log_total = log_term
    log_omitted = -math.inf
    log_remainder = math.inf
    terms_evaluated = 1

    while terms_evaluated < term_limit:
        log_term += _log_successive_squared_l2_weight_ratio(
            degree,
            boundary_layer.localization_parameter,
        )
        degree += 2
        log_total = _logaddexp(log_total, log_term)
        if degree > cutoff:
            log_omitted = _logaddexp(log_omitted, log_term)
        terms_evaluated += 1
        log_remainder = _log_remaining_squared_l2_weight_bound(
            degree,
            log_term,
            boundary_layer.localization_parameter,
        )
        if (
            degree > cutoff
            and log_remainder <= log_tolerance
            and log_remainder <= log_tolerance + log_total
        ):
            return _squared_l2_fraction_certificate(
                boundary_layer,
                cutoff,
                log_total,
                log_omitted,
                log_remainder,
                terms_evaluated,
                converged=True,
            )

    return _squared_l2_fraction_certificate(
        boundary_layer,
        cutoff,
        log_total,
        log_omitted,
        log_remainder,
        terms_evaluated,
        converged=False,
    )

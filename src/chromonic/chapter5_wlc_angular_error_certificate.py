"""Fail-closed radii certificate for Chapter 5 angular truncation error."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Chapter5WLCObservableAngularErrorInput:
    """Independent derivative and direct-tail data for one observable."""

    name: str
    center_value: float
    root_lipschitz_bound: float
    direct_tail_error_bound: float
    enclosure_certified: bool


@dataclass(frozen=True)
class Chapter5WLCObservableAngularErrorBound:
    """Outward error interval for one observable at the continuum root."""

    name: str
    center_value: float
    root_lipschitz_bound: float
    direct_tail_error_bound: float
    absolute_error_bound: float
    lower_bound: float
    upper_bound: float
    enclosure_certified: bool


@dataclass(frozen=True)
class Chapter5WLCAngularErrorCertificate:
    """Complete angular-tail, root-displacement, and observable certificate."""

    persistence_length: float
    retained_maximum_degree: int
    source_tail_bound: float
    complete_residual_tail_bound: float
    total_residual_perturbation_bound: float
    complete_inverse_norm_bound: float
    complete_jacobian_variation_bound: float
    contraction_bound: float
    proposed_root_radius: float
    root_displacement_bound: float
    radius_slack: float
    isotropic_tail_gap_lower_bound: float
    nematic_tail_gap_lower_bound: float
    observable_bounds: tuple[Chapter5WLCObservableAngularErrorBound, ...]
    directed_rounding_closed: bool
    radii_inequality_closed: bool
    tail_gaps_certified_positive: bool
    observables_certified: bool
    source_tail_certified: bool
    residual_tail_certified: bool
    complete_inverse_certified: bool
    jacobian_variation_certified: bool
    tail_gap_enclosures_certified: bool
    angular_error_certified: bool
    status: str


def _real(value: object, name: str) -> float:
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
    scalar = _real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _nonnegative(value: object, name: str) -> float:
    scalar = _real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _upper(value: Decimal) -> float:
    return math.nextafter(float(value), math.inf)


def _lower(value: Decimal) -> float:
    return math.nextafter(float(value), -math.inf)


def certify_chapter5_wlc_angular_error(
    *,
    persistence_length: float,
    retained_maximum_degree: int,
    source_tail_bound: float,
    complete_residual_tail_bound: float,
    complete_inverse_norm_bound: float,
    complete_jacobian_variation_bound: float,
    proposed_root_radius: float,
    isotropic_tail_gap_center: float,
    nematic_tail_gap_center: float,
    isotropic_tail_gap_lipschitz_bound: float,
    nematic_tail_gap_lipschitz_bound: float,
    isotropic_tail_gap_direct_error_bound: float,
    nematic_tail_gap_direct_error_bound: float,
    observable_inputs: tuple[Chapter5WLCObservableAngularErrorInput, ...],
    source_tail_certified: bool,
    residual_tail_certified: bool,
    complete_inverse_certified: bool,
    jacobian_variation_certified: bool,
    tail_gap_enclosures_certified: bool,
) -> Chapter5WLCAngularErrorCertificate:
    """Apply a Newton--Kantorovich perturbation bound with outward rounding.

    If ``K`` bounds the inverse complete coexistence Jacobian, ``delta`` bounds
    its variation including the omitted angular sector, and ``epsilon`` bounds
    the complete residual perturbation, then ``q=K*delta<1`` and

    ``K*epsilon/(1-q) < r``

    enclose one continuum root in the proposed radius ``r``.  Scientific
    promotion additionally requires independent certificates for every input
    bound and for every reported observable.
    """

    persistence = _positive(persistence_length, "persistence_length")
    if (
        isinstance(retained_maximum_degree, (bool, np.bool_))
        or not isinstance(retained_maximum_degree, (int, np.integer))
        or retained_maximum_degree < 2
        or retained_maximum_degree % 2
    ):
        raise ValueError("retained_maximum_degree must be a positive even integer")
    source_tail = _nonnegative(source_tail_bound, "source_tail_bound")
    residual_tail = _nonnegative(
        complete_residual_tail_bound,
        "complete_residual_tail_bound",
    )
    inverse = _positive(
        complete_inverse_norm_bound,
        "complete_inverse_norm_bound",
    )
    variation = _nonnegative(
        complete_jacobian_variation_bound,
        "complete_jacobian_variation_bound",
    )
    radius = _positive(proposed_root_radius, "proposed_root_radius")
    gap_i = _positive(isotropic_tail_gap_center, "isotropic_tail_gap_center")
    gap_n = _positive(nematic_tail_gap_center, "nematic_tail_gap_center")
    gap_i_lipschitz = _nonnegative(
        isotropic_tail_gap_lipschitz_bound,
        "isotropic_tail_gap_lipschitz_bound",
    )
    gap_n_lipschitz = _nonnegative(
        nematic_tail_gap_lipschitz_bound,
        "nematic_tail_gap_lipschitz_bound",
    )
    gap_i_tail = _nonnegative(
        isotropic_tail_gap_direct_error_bound,
        "isotropic_tail_gap_direct_error_bound",
    )
    gap_n_tail = _nonnegative(
        nematic_tail_gap_direct_error_bound,
        "nematic_tail_gap_direct_error_bound",
    )
    flags = (
        _flag(source_tail_certified, "source_tail_certified"),
        _flag(residual_tail_certified, "residual_tail_certified"),
        _flag(complete_inverse_certified, "complete_inverse_certified"),
        _flag(jacobian_variation_certified, "jacobian_variation_certified"),
        _flag(
            tail_gap_enclosures_certified,
            "tail_gap_enclosures_certified",
        ),
    )
    if not isinstance(observable_inputs, tuple) or not observable_inputs:
        raise ValueError("observable_inputs must be a nonempty tuple")
    names: set[str] = set()
    normalized_observables = []
    for item in observable_inputs:
        if not isinstance(item, Chapter5WLCObservableAngularErrorInput):
            raise TypeError(
                "observable_inputs must contain "
                "Chapter5WLCObservableAngularErrorInput values"
            )
        if not item.name or item.name in names:
            raise ValueError("observable names must be nonempty and unique")
        names.add(item.name)
        normalized_observables.append(
            (
                item.name,
                _real(item.center_value, f"{item.name}.center_value"),
                _nonnegative(
                    item.root_lipschitz_bound,
                    f"{item.name}.root_lipschitz_bound",
                ),
                _nonnegative(
                    item.direct_tail_error_bound,
                    f"{item.name}.direct_tail_error_bound",
                ),
                _flag(
                    item.enclosure_certified,
                    f"{item.name}.enclosure_certified",
                ),
            )
        )

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        epsilon_decimal = Decimal.from_float(source_tail) + Decimal.from_float(
            residual_tail
        )
        contraction_decimal = Decimal.from_float(inverse) * Decimal.from_float(
            variation
        )
        if contraction_decimal < Decimal(1):
            displacement_decimal = (
                Decimal.from_float(inverse)
                * epsilon_decimal
                / (Decimal(1) - contraction_decimal)
            )
        else:
            displacement_decimal = Decimal("Infinity")
        displacement = (
            _upper(displacement_decimal)
            if displacement_decimal.is_finite()
            else math.inf
        )
        epsilon = _upper(epsilon_decimal)
        contraction = _upper(contraction_decimal)

        observable_bounds = []
        for name, center, lipschitz, direct_tail, certified in normalized_observables:
            error_decimal = (
                Decimal.from_float(lipschitz) * displacement_decimal
                + Decimal.from_float(direct_tail)
            )
            error = (
                _upper(error_decimal)
                if error_decimal.is_finite()
                else math.inf
            )
            context.rounding = ROUND_FLOOR
            lower_decimal = Decimal.from_float(center) - error_decimal
            context.rounding = ROUND_CEILING
            upper_decimal = Decimal.from_float(center) + error_decimal
            observable_bounds.append(
                Chapter5WLCObservableAngularErrorBound(
                    name=name,
                    center_value=center,
                    root_lipschitz_bound=lipschitz,
                    direct_tail_error_bound=direct_tail,
                    absolute_error_bound=error,
                    lower_bound=(
                        _lower(lower_decimal)
                        if lower_decimal.is_finite()
                        else -math.inf
                    ),
                    upper_bound=(
                        _upper(upper_decimal)
                        if upper_decimal.is_finite()
                        else math.inf
                    ),
                    enclosure_certified=certified,
                )
            )

        gap_i_error = (
            Decimal.from_float(gap_i_lipschitz) * displacement_decimal
            + Decimal.from_float(gap_i_tail)
        )
        gap_n_error = (
            Decimal.from_float(gap_n_lipschitz) * displacement_decimal
            + Decimal.from_float(gap_n_tail)
        )
        context.rounding = ROUND_FLOOR
        gap_i_lower = Decimal.from_float(gap_i) - gap_i_error
        gap_n_lower = Decimal.from_float(gap_n) - gap_n_error
        radius_slack = Decimal.from_float(radius) - displacement_decimal

    finite_arithmetic = bool(
        math.isfinite(epsilon)
        and math.isfinite(contraction)
        and math.isfinite(displacement)
        and all(
            math.isfinite(value)
            for bound in observable_bounds
            for value in (
                bound.absolute_error_bound,
                bound.lower_bound,
                bound.upper_bound,
            )
        )
    )
    gap_i_lower_float = (
        _lower(gap_i_lower) if gap_i_lower.is_finite() else -math.inf
    )
    gap_n_lower_float = (
        _lower(gap_n_lower) if gap_n_lower.is_finite() else -math.inf
    )
    radius_slack_float = (
        _lower(radius_slack) if radius_slack.is_finite() else -math.inf
    )
    radii_closed = bool(
        finite_arithmetic
        and contraction < 1.0
        and displacement < radius
        and radius_slack_float > 0.0
    )
    gaps_positive = bool(
        gap_i_lower_float > 0.0 and gap_n_lower_float > 0.0
    )
    observables_certified = bool(
        all(bound.enclosure_certified for bound in observable_bounds)
    )
    certified = bool(
        radii_closed
        and gaps_positive
        and observables_certified
        and all(flags)
    )
    return Chapter5WLCAngularErrorCertificate(
        persistence_length=persistence,
        retained_maximum_degree=int(retained_maximum_degree),
        source_tail_bound=source_tail,
        complete_residual_tail_bound=residual_tail,
        total_residual_perturbation_bound=epsilon,
        complete_inverse_norm_bound=inverse,
        complete_jacobian_variation_bound=variation,
        contraction_bound=contraction,
        proposed_root_radius=radius,
        root_displacement_bound=displacement,
        radius_slack=radius_slack_float,
        isotropic_tail_gap_lower_bound=gap_i_lower_float,
        nematic_tail_gap_lower_bound=gap_n_lower_float,
        observable_bounds=tuple(observable_bounds),
        directed_rounding_closed=finite_arithmetic,
        radii_inequality_closed=radii_closed,
        tail_gaps_certified_positive=gaps_positive,
        observables_certified=observables_certified,
        source_tail_certified=flags[0],
        residual_tail_certified=flags[1],
        complete_inverse_certified=flags[2],
        jacobian_variation_certified=flags[3],
        tail_gap_enclosures_certified=flags[4],
        angular_error_certified=certified,
        status=(
            "chapter5_wlc_angular_error_certified"
            if certified
            else "chapter5_wlc_angular_error_open"
        ),
    )

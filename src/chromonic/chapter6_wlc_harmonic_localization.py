"""Harmonic selection-rule bounds for one Chapter 6 high-mode insertion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

from chromonic.chapter6_wlc_high_resolvent import (
    Chapter6WLCHighResolventBound,
)


@dataclass(frozen=True)
class Chapter6WLCHarmonicLocalizedProjectorBound:
    """One-high multilinear Riesz-projector bound."""

    low_maximum_degree: int
    high_minimum_degree: int
    derivative_order: int
    high_direction_norm: float
    other_direction_norms: tuple[float, ...]
    contour_radius: float
    full_resolvent_norm_upper: float
    high_row_resolvent_norm_upper: float
    localized_resolvent_pair_prefactor: float
    generic_resolvent_pair_prefactor: float
    localization_ratio: float
    projector_derivative_bound: float
    generic_projector_derivative_bound: float
    harmonic_support_separated: bool
    high_resolvent_consumed: bool
    conditional_only: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.harmonic_support_separated
            and self.high_resolvent_consumed
            and self.localization_ratio < 1.0
            and self.projector_derivative_bound
            < self.generic_projector_derivative_bound
            and self.conditional_only
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_harmonic_localized_projector_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCHarmonicLocalizedPrincipalFirstDerivative:
    """One continuum-high first derivative of the principal eigenvalue."""

    low_maximum_degree: int
    high_minimum_degree: int
    high_direction_norm: float
    principal_high_tail_norm_upper: float
    localization_factor: float
    first_derivative_bound: float
    harmonic_support_separated: bool
    principal_tail_consumed: bool
    conditional_only: bool
    higher_principal_derivatives_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.harmonic_support_separated
            and self.principal_tail_consumed
            and self.localization_factor < 1.0
            and self.first_derivative_bound <= self.high_direction_norm
            and self.conditional_only
            and not self.higher_principal_derivatives_certified
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_harmonic_localized_principal_first_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCHarmonicLocalizedPrincipalSecondDerivative:
    """One-high mixed second derivative of the principal eigenvalue."""

    low_maximum_degree: int
    high_minimum_degree: int
    high_direction_norm: float
    other_direction_norm: float
    principal_high_tail_norm_upper: float
    reduced_resolvent_norm_upper: float
    reduced_high_row_norm_upper: float
    localized_state_response_factor: float
    generic_state_response_factor: float
    localization_ratio: float
    second_derivative_bound: float
    generic_second_derivative_bound: float
    harmonic_support_separated: bool
    reduced_high_row_consumed: bool
    conditional_only: bool
    higher_principal_derivatives_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.harmonic_support_separated
            and self.reduced_high_row_consumed
            and self.localization_ratio < 1.0
            and self.second_derivative_bound
            < self.generic_second_derivative_bound
            and self.conditional_only
            and not self.higher_principal_derivatives_certified
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_harmonic_localized_principal_second_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCHarmonicLocalizedPrincipalHigherDerivative:
    """One-high principal derivative from a finite-rank projector pairing."""

    derivative_order: int
    projector_derivative_order: int
    low_maximum_degree: int
    high_minimum_degree: int
    high_direction_norm: float
    other_direction_norms: tuple[float, ...]
    paired_direction_norm: float
    projector_rank_upper_bound: int
    localized_projector_derivative_bound: float
    generic_projector_derivative_bound: float
    localization_ratio: float
    principal_derivative_bound: float
    generic_principal_derivative_bound: float
    harmonic_support_separated: bool
    localized_projector_consumed: bool
    finite_rank_pairing_consumed: bool
    conditional_only: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.derivative_order in (3, 4)
            and self.projector_derivative_order
            == self.derivative_order - 1
            and self.harmonic_support_separated
            and self.localized_projector_consumed
            and self.finite_rank_pairing_consumed
            and self.localization_ratio < 1.0
            and self.principal_derivative_bound
            < self.generic_principal_derivative_bound
            and self.conditional_only
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_harmonic_localized_principal_higher_closed"
        )


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _direction_norms(values: object) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("other_direction_norms must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("other_direction_norms must be a sequence") from error
    if len(raw) > 3:
        raise ValueError(
            "other_direction_norms must contain at most three values"
        )
    return tuple(
        _nonnegative_real(value, f"other_direction_norms[{index}]")
        for index, value in enumerate(raw)
    )


def evaluate_chapter6_harmonic_localized_principal_first_derivative(
    high_resolvent: Chapter6WLCHighResolventBound,
    low_maximum_degree: int,
    high_minimum_degree: int,
    high_direction_norm: float,
) -> Chapter6WLCHarmonicLocalizedPrincipalFirstDerivative:
    """Bound ``D kappa[V_high]`` from the principal angular tail.

    If ``psi=p+q`` is the normalized principal eigenfunction split at degree
    ``L`` and ``P_L V_high P_L=0``, then

    ``|<psi,V_high psi>|
      <= (2 ||p|| ||q|| + ||q||^2) ||V_high||``.

    The high-projector row bound supplies an upper bound for ``||q||``
    uniformly on the operator ball.  The displayed factor is increasing for
    ``0<=||q||<=1/sqrt(2)``, which contains the certified working ball.
    """

    if not isinstance(high_resolvent, Chapter6WLCHighResolventBound):
        raise TypeError(
            "high_resolvent must be a Chapter6WLCHighResolventBound"
        )
    if not high_resolvent.closed:
        raise ValueError("high_resolvent must be closed")
    low = _even_degree(low_maximum_degree, "low_maximum_degree")
    high = _even_degree(high_minimum_degree, "high_minimum_degree")
    if high <= 2 * low:
        raise ValueError(
            "high_minimum_degree must be strictly above twice the low cutoff"
        )
    high_norm = _nonnegative_real(
        high_direction_norm,
        "high_direction_norm",
    )
    tail = float(high_resolvent.high_projector_row_norm_upper)
    if not 0.0 <= tail <= 1.0 / math.sqrt(2.0):
        raise ValueError(
            "principal high-tail norm bound must not exceed 1/sqrt(2)"
        )
    low_norm = float(math.sqrt(max(0.0, 1.0 - tail**2)))
    factor = float(2.0 * low_norm * tail + tail**2)
    derivative = float(factor * high_norm)
    values = (tail, low_norm, factor, derivative)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(
            "derived principal first-derivative bound must be finite"
        )
    separated = bool(high > 2 * low)
    consumed = bool(
        high_resolvent.high_block_resolvent_closed
        and high_resolvent.operator_ball_enclosed
        and tail < 1.0
    )
    closed = bool(
        separated
        and consumed
        and factor < 1.0
        and derivative <= high_norm
    )
    return Chapter6WLCHarmonicLocalizedPrincipalFirstDerivative(
        low_maximum_degree=low,
        high_minimum_degree=high,
        high_direction_norm=high_norm,
        principal_high_tail_norm_upper=tail,
        localization_factor=factor,
        first_derivative_bound=derivative,
        harmonic_support_separated=separated,
        principal_tail_consumed=consumed,
        conditional_only=True,
        higher_principal_derivatives_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_harmonic_localized_principal_first_closed"
            if closed
            else "chapter6_wlc_harmonic_localized_principal_first_not_closed"
        ),
    )


def evaluate_chapter6_harmonic_localized_principal_second_derivative(
    high_resolvent: Chapter6WLCHighResolventBound,
    low_maximum_degree: int,
    high_minimum_degree: int,
    high_direction_norm: float,
    other_direction_norm: float,
) -> Chapter6WLCHarmonicLocalizedPrincipalSecondDerivative:
    """Bound one-high ``D^2 kappa[V_high,V]``.

    Let ``S`` be the reduced resolvent at the principal eigenvalue.  The Riesz
    representation of ``S`` transfers the uniform contour estimate to
    ``||S Q_L||<=a``, while the exact working-ball gap gives
    ``||S||<=s=1/Delta``.  Since ``V_high P_L psi`` lies in the high sector,

    ``||S V_high psi||
      <= (a sqrt(1-x^2)+s x) ||V_high||``,

    where ``x=||Q_L psi||<=q``.  The returned response factor maximizes this
    expression on ``0<=x<=q`` before applying it to both symmetric terms in
    the second derivative.
    """

    if not isinstance(high_resolvent, Chapter6WLCHighResolventBound):
        raise TypeError(
            "high_resolvent must be a Chapter6WLCHighResolventBound"
        )
    if not high_resolvent.closed:
        raise ValueError("high_resolvent must be closed")
    low = _even_degree(low_maximum_degree, "low_maximum_degree")
    high = _even_degree(high_minimum_degree, "high_minimum_degree")
    if high <= 2 * low:
        raise ValueError(
            "high_minimum_degree must be strictly above twice the low cutoff"
        )
    high_norm = _nonnegative_real(
        high_direction_norm,
        "high_direction_norm",
    )
    other_norm = _nonnegative_real(
        other_direction_norm,
        "other_direction_norm",
    )
    tail = float(high_resolvent.high_projector_row_norm_upper)
    reduced = float(1.0 / high_resolvent.uniform_gap_lower)
    reduced_high = float(high_resolvent.high_row_resolvent_norm_upper)
    critical_tail = float(
        reduced / math.hypot(reduced_high, reduced)
    )
    maximizing_tail = min(tail, critical_tail)
    low_norm = float(math.sqrt(max(0.0, 1.0 - maximizing_tail**2)))
    response = float(
        reduced_high * low_norm + reduced * maximizing_tail
    )
    generic_response = reduced
    ratio = float(response / generic_response)
    direction_product = float(high_norm * other_norm)
    localized = float(2.0 * response * direction_product)
    generic = float(2.0 * generic_response * direction_product)
    values = (
        tail,
        reduced,
        reduced_high,
        response,
        generic_response,
        ratio,
        localized,
        generic,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(
            "derived principal second-derivative bound must be finite"
        )
    separated = bool(high > 2 * low)
    consumed = bool(
        high_resolvent.high_block_resolvent_closed
        and high_resolvent.operator_ball_enclosed
        and reduced_high < reduced
        and tail < 1.0
    )
    closed = bool(
        separated
        and consumed
        and ratio < 1.0
        and localized < generic
    )
    return Chapter6WLCHarmonicLocalizedPrincipalSecondDerivative(
        low_maximum_degree=low,
        high_minimum_degree=high,
        high_direction_norm=high_norm,
        other_direction_norm=other_norm,
        principal_high_tail_norm_upper=tail,
        reduced_resolvent_norm_upper=reduced,
        reduced_high_row_norm_upper=reduced_high,
        localized_state_response_factor=response,
        generic_state_response_factor=generic_response,
        localization_ratio=ratio,
        second_derivative_bound=localized,
        generic_second_derivative_bound=generic,
        harmonic_support_separated=separated,
        reduced_high_row_consumed=consumed,
        conditional_only=True,
        higher_principal_derivatives_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_harmonic_localized_principal_second_closed"
            if closed
            else "chapter6_wlc_harmonic_localized_principal_second_not_closed"
        ),
    )


def evaluate_chapter6_harmonic_localized_principal_higher_derivative(
    high_resolvent: Chapter6WLCHighResolventBound,
    derivative_order: int,
    low_maximum_degree: int,
    high_minimum_degree: int,
    high_direction_norm: float,
    other_direction_norms: object,
) -> Chapter6WLCHarmonicLocalizedPrincipalHigherDerivative:
    """Bound a one-high third or fourth principal eigenvalue derivative.

    For a simple normalized eigenvector ``u``, the mixed derivative
    ``D^m P`` of ``P=|u><u|`` is a sum of at most ``2^m`` rank-one terms.
    Consequently

    ``|tr(V D^m P)| <= 2^m ||V|| ||D^m P||``.

    Taking ``m=n-1`` and differentiating
    ``D kappa[V]=tr(PV)`` converts the localized projector theorem into a
    one-high bound for ``D^n kappa``.  This closes only the stated principal
    channel; it does not certify the fixed-mass tensor or continuum source.
    """

    if (
        isinstance(derivative_order, bool)
        or not isinstance(derivative_order, Integral)
        or int(derivative_order) not in (3, 4)
    ):
        raise ValueError("derivative_order must be three or four")
    order = int(derivative_order)
    norms = _direction_norms(other_direction_norms)
    if len(norms) != order - 1:
        raise ValueError(
            "other_direction_norms must contain derivative_order - 1 values"
        )
    projector_norms = norms[:-1]
    paired_norm = norms[-1]
    projector = evaluate_chapter6_harmonic_localized_projector_bound(
        high_resolvent,
        low_maximum_degree=low_maximum_degree,
        high_minimum_degree=high_minimum_degree,
        high_direction_norm=high_direction_norm,
        other_direction_norms=projector_norms,
    )
    rank_bound = 2 ** (order - 1)
    localized = float(
        rank_bound
        * paired_norm
        * projector.projector_derivative_bound
    )
    generic = float(
        rank_bound
        * paired_norm
        * projector.generic_projector_derivative_bound
    )
    ratio = float(localized / generic) if generic > 0.0 else 0.0
    values = (paired_norm, localized, generic, ratio)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(
            "derived principal higher-derivative bound must be finite"
        )
    pairing = bool(
        rank_bound == 2 ** projector.derivative_order
        and projector.derivative_order == order - 1
    )
    closed = bool(
        projector.closed
        and pairing
        and ratio < 1.0
        and localized < generic
    )
    return Chapter6WLCHarmonicLocalizedPrincipalHigherDerivative(
        derivative_order=order,
        projector_derivative_order=projector.derivative_order,
        low_maximum_degree=projector.low_maximum_degree,
        high_minimum_degree=projector.high_minimum_degree,
        high_direction_norm=projector.high_direction_norm,
        other_direction_norms=norms,
        paired_direction_norm=paired_norm,
        projector_rank_upper_bound=rank_bound,
        localized_projector_derivative_bound=(
            projector.projector_derivative_bound
        ),
        generic_projector_derivative_bound=(
            projector.generic_projector_derivative_bound
        ),
        localization_ratio=ratio,
        principal_derivative_bound=localized,
        generic_principal_derivative_bound=generic,
        harmonic_support_separated=(
            projector.harmonic_support_separated
        ),
        localized_projector_consumed=projector.closed,
        finite_rank_pairing_consumed=pairing,
        conditional_only=True,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_harmonic_localized_principal_higher_closed"
            if closed
            else "chapter6_wlc_harmonic_localized_principal_higher_not_closed"
        ),
    )


def evaluate_chapter6_harmonic_localized_projector_bound(
    high_resolvent: Chapter6WLCHighResolventBound,
    low_maximum_degree: int,
    high_minimum_degree: int,
    high_direction_norm: float,
    other_direction_norms: object = (),
) -> Chapter6WLCHarmonicLocalizedProjectorBound:
    """Bound one high harmonic insertion in a projector derivative.

    The spherical-harmonic triangle rule gives ``P_L V_high P_L=0`` whenever
    every harmonic in ``V_high`` has degree strictly above ``2L``.  If ``R`` is
    a Riesz resolvent, ``||R||<=g`` and both ``||Q_L R||`` and ``||R Q_L||``
    are at most ``a``.  Therefore

    ``||R V_high R|| <= (2 g a + a^2) ||V_high||``.

    In a derivative of order ``k``, the remaining ``k-1`` directions consume
    one global resolvent each.  Summing the ``k!`` Riesz permutations yields

    ``k! r (2 g a + a^2) g^(k-1) prod_i ||V_i||``.
    """

    if not isinstance(high_resolvent, Chapter6WLCHighResolventBound):
        raise TypeError(
            "high_resolvent must be a Chapter6WLCHighResolventBound"
        )
    if not high_resolvent.closed:
        raise ValueError("high_resolvent must be closed")
    low = _even_degree(low_maximum_degree, "low_maximum_degree")
    high = _even_degree(high_minimum_degree, "high_minimum_degree")
    if high <= 2 * low:
        raise ValueError(
            "high_minimum_degree must be strictly above twice the low cutoff"
        )
    high_norm = _nonnegative_real(
        high_direction_norm,
        "high_direction_norm",
    )
    other_norms = _direction_norms(other_direction_norms)
    order = len(other_norms) + 1

    radius = float(high_resolvent.contour_radius)
    full = float(high_resolvent.full_resolvent_norm_upper)
    high_row = float(high_resolvent.high_row_resolvent_norm_upper)
    localized_pair = float(2.0 * full * high_row + high_row**2)
    generic_pair = float(full**2)
    ratio = float(localized_pair / generic_pair)
    direction_product = float(high_norm * math.prod(other_norms))
    combinatorial = float(math.factorial(order) * radius)
    localized = float(
        combinatorial
        * localized_pair
        * full ** (order - 1)
        * direction_product
    )
    generic = float(
        combinatorial
        * generic_pair
        * full ** (order - 1)
        * direction_product
    )
    values = (
        radius,
        full,
        high_row,
        localized_pair,
        generic_pair,
        ratio,
        localized,
        generic,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("derived harmonic-localization bounds must be finite")
    separated = bool(high > 2 * low)
    consumed = bool(
        high_resolvent.high_block_resolvent_closed
        and high_resolvent.operator_ball_enclosed
        and high_row <= full
    )
    improved = bool(
        separated
        and consumed
        and ratio < 1.0
        and localized < generic
    )
    return Chapter6WLCHarmonicLocalizedProjectorBound(
        low_maximum_degree=low,
        high_minimum_degree=high,
        derivative_order=order,
        high_direction_norm=high_norm,
        other_direction_norms=other_norms,
        contour_radius=radius,
        full_resolvent_norm_upper=full,
        high_row_resolvent_norm_upper=high_row,
        localized_resolvent_pair_prefactor=localized_pair,
        generic_resolvent_pair_prefactor=generic_pair,
        localization_ratio=ratio,
        projector_derivative_bound=localized,
        generic_projector_derivative_bound=generic,
        harmonic_support_separated=separated,
        high_resolvent_consumed=consumed,
        conditional_only=True,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_harmonic_localized_projector_closed"
            if improved
            else "chapter6_wlc_harmonic_localized_projector_not_closed"
        ),
    )

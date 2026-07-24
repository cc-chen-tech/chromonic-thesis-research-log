"""One-high fixed-mass fourth-response reduction for the Chapter 6 WLC."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from chromonic.chapter6_wlc_outward_length_tail import (
    chapter6_geometric_moment_tail,
)


@dataclass(frozen=True)
class Chapter6WLCOneHighFixedMassReduction:
    """Conditional one-high fourth-response budget in the principal gauge."""

    activity_prefactor: float
    molecular_density: float
    reduced_multiplier_lower: float
    reduced_multiplier_derivative_bounds: tuple[float, float, float]
    principal_fourth_derivative_bound: float
    projector_mixed_derivative_bounds: tuple[float, float, float, float]
    transverse_mixed_derivative_prefactors: tuple[
        float,
        float,
        float,
        float,
    ]
    transverse_decay_rate: float
    geometric_ratio: float
    transverse_geometric_ratio: float
    projector_shape_fourth_bound: float
    transverse_shape_fourth_bound: float
    total_fourth_bound: float
    mixed_fourth_response_target: float
    remaining_transverse_allowance: float
    remaining_total_margin: float
    exact_one_high_product_rule_closed: bool
    conditional_budget_positive: bool
    reduced_multiplier_uniformly_enclosed: bool
    transverse_semigroup_certified: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_one_high_product_rule_closed
            and not self.reduced_multiplier_uniformly_enclosed
            and not self.transverse_semigroup_certified
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_one_high_fixed_mass_reduction_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _nonnegative_tuple(
    values: object,
    *,
    length: int,
    name: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error
    if len(raw) != length:
        raise ValueError(f"{name} must contain exactly {length} values")
    return tuple(
        _nonnegative_real(value, f"{name}[{index}]")
        for index, value in enumerate(raw)
    )


def _finite_tuple(
    values: object,
    *,
    length: int,
    name: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error
    if len(raw) != length:
        raise ValueError(f"{name} must contain exactly {length} values")
    return tuple(
        _finite_real(value, f"{name}[{index}]")
        for index, value in enumerate(raw)
    )


def _shape_fourth_bound(
    *,
    ratio: float,
    derivative_bounds: tuple[float, float, float, float],
    multiplier_bounds: tuple[float, float, float],
) -> float:
    moments = tuple(
        chapter6_geometric_moment_tail(ratio, 1, order)
        for order in range(4)
    )
    mu1, mu2, mu3 = multiplier_bounds
    first, second, third, fourth = derivative_bounds
    return float(
        fourth * moments[0]
        + 3.0 * mu1 * third * moments[1]
        + second
        * (
            3.0 * mu1**2 * moments[2]
            + 3.0 * mu2 * moments[1]
        )
        + first
        * (
            mu3 * moments[1]
            + 3.0 * mu1 * mu2 * moments[2]
            + mu1**3 * moments[3]
        )
    )


def chapter6_transport_reduced_multiplier_bounds(
    *,
    source_reduced_multiplier_bounds: object,
    energy_radius: float,
    multiplier_higher_derivative_bounds: object,
    principal_higher_derivative_bounds: object,
) -> tuple[float, float, float]:
    """Transport source ``D^1..D^3 mu`` bounds across an energy ball.

    Since ``mu=lambda-kappa``, the fundamental theorem of calculus along a
    radial segment gives

    ``M_k(r) <= M_k(0) + r (L_(k+1) + K_(k+1))``.

    The higher derivative inputs are multilinear norms; the source inputs may
    be any dominating norms, including the reconstructed Frobenius norms.
    """

    source = _nonnegative_tuple(
        source_reduced_multiplier_bounds,
        length=3,
        name="source_reduced_multiplier_bounds",
    )
    radius = _positive_real(energy_radius, "energy_radius")
    multiplier = _nonnegative_tuple(
        multiplier_higher_derivative_bounds,
        length=3,
        name="multiplier_higher_derivative_bounds",
    )
    principal = _nonnegative_tuple(
        principal_higher_derivative_bounds,
        length=3,
        name="principal_higher_derivative_bounds",
    )
    return tuple(
        float(base + radius * (lambda_bound + kappa_bound))
        for base, lambda_bound, kappa_bound in zip(
            source,
            multiplier,
            principal,
        )
    )  # type: ignore[return-value]


def chapter6_one_high_fixed_mass_signed_projector_response(
    *,
    activity_prefactor: float,
    molecular_density: float,
    reduced_multiplier: float,
    reduced_multiplier_derivatives: object,
    projector_endpoint_derivatives: object,
    principal_fourth_derivative: float,
) -> float:
    """Evaluate the signed nondecaying repeated-direction response.

    This is the exact principal/projector part of
    ``D_h D_f^3 F / rho`` specialized to ``h=f``.  It is intended for
    source diagnostics where signed derivative jets are available.
    """

    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    reduced = _positive_real(reduced_multiplier, "reduced_multiplier")
    multiplier = _finite_tuple(
        reduced_multiplier_derivatives,
        length=3,
        name="reduced_multiplier_derivatives",
    )
    endpoint = _finite_tuple(
        projector_endpoint_derivatives,
        length=4,
        name="projector_endpoint_derivatives",
    )
    principal = _finite_real(
        principal_fourth_derivative,
        "principal_fourth_derivative",
    )
    ratio = float(math.exp(-reduced))
    moments = tuple(
        chapter6_geometric_moment_tail(ratio, 1, order)
        for order in range(4)
    )
    mu1, mu2, mu3 = multiplier
    p1, p2, p3, p4 = endpoint
    bracket = float(
        p4 * moments[0]
        - 3.0 * mu1 * p3 * moments[1]
        + p2
        * (
            3.0 * mu1**2 * moments[2]
            - 3.0 * mu2 * moments[1]
        )
        + p1
        * (
            -mu3 * moments[1]
            + 3.0 * mu1 * mu2 * moments[2]
            - mu1**3 * moments[3]
        )
    )
    return float(principal - activity * bracket / density)


def evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
    *,
    activity_prefactor: float,
    molecular_density: float,
    reduced_multiplier_lower: float,
    reduced_multiplier_derivative_bounds: object,
    principal_fourth_derivative_bound: float,
    projector_mixed_derivative_bounds: object,
    transverse_mixed_derivative_prefactors: object,
    transverse_decay_rate: float,
    mixed_fourth_response_target: float,
) -> Chapter6WLCOneHighFixedMassReduction:
    """Reduce one high and three common directions at fixed molecular mass.

    If ``A_h^(j)(n)`` denotes one high derivative and ``j`` derivatives in
    the common direction of the normalized angular endpoint, then

    ``d^3[e^(-n mu) A_h]`` contains only ``mu'``, ``mu''`` and ``mu'''``.
    No high-direction multiplier derivative appears.  The supplied projector
    bounds are independent of ``n``; the transverse prefactors are multiplied
    by ``exp(-n * transverse_decay_rate)``.
    """

    activity = _positive_real(activity_prefactor, "activity_prefactor")
    density = _positive_real(molecular_density, "molecular_density")
    reduced = _positive_real(
        reduced_multiplier_lower,
        "reduced_multiplier_lower",
    )
    multiplier = _nonnegative_tuple(
        reduced_multiplier_derivative_bounds,
        length=3,
        name="reduced_multiplier_derivative_bounds",
    )
    principal = _nonnegative_real(
        principal_fourth_derivative_bound,
        "principal_fourth_derivative_bound",
    )
    projector = _nonnegative_tuple(
        projector_mixed_derivative_bounds,
        length=4,
        name="projector_mixed_derivative_bounds",
    )
    transient = _nonnegative_tuple(
        transverse_mixed_derivative_prefactors,
        length=4,
        name="transverse_mixed_derivative_prefactors",
    )
    transient_decay = _positive_real(
        transverse_decay_rate,
        "transverse_decay_rate",
    )
    target = _positive_real(
        mixed_fourth_response_target,
        "mixed_fourth_response_target",
    )

    ratio = float(math.exp(-reduced))
    transient_ratio = float(math.exp(-(reduced + transient_decay)))
    scale = float(activity / density)
    projector_shape = float(
        scale
        * _shape_fourth_bound(
            ratio=ratio,
            derivative_bounds=projector,  # type: ignore[arg-type]
            multiplier_bounds=multiplier,  # type: ignore[arg-type]
        )
    )
    transverse_shape = float(
        scale
        * _shape_fourth_bound(
            ratio=transient_ratio,
            derivative_bounds=transient,  # type: ignore[arg-type]
            multiplier_bounds=multiplier,  # type: ignore[arg-type]
        )
    )
    total = float(principal + projector_shape + transverse_shape)
    remaining_transverse = float(target - principal - projector_shape)
    remaining_total = float(target - total)
    diagnostics = (
        ratio,
        transient_ratio,
        projector_shape,
        transverse_shape,
        total,
        remaining_transverse,
        remaining_total,
    )
    identity_closed = bool(
        0.0 < transient_ratio < ratio < 1.0
        and all(math.isfinite(value) for value in diagnostics)
    )
    budget_positive = bool(identity_closed and remaining_total > 0.0)
    return Chapter6WLCOneHighFixedMassReduction(
        activity_prefactor=activity,
        molecular_density=density,
        reduced_multiplier_lower=reduced,
        reduced_multiplier_derivative_bounds=multiplier,  # type: ignore[arg-type]
        principal_fourth_derivative_bound=principal,
        projector_mixed_derivative_bounds=projector,  # type: ignore[arg-type]
        transverse_mixed_derivative_prefactors=transient,  # type: ignore[arg-type]
        transverse_decay_rate=transient_decay,
        geometric_ratio=ratio,
        transverse_geometric_ratio=transient_ratio,
        projector_shape_fourth_bound=projector_shape,
        transverse_shape_fourth_bound=transverse_shape,
        total_fourth_bound=total,
        mixed_fourth_response_target=target,
        remaining_transverse_allowance=remaining_transverse,
        remaining_total_margin=remaining_total,
        exact_one_high_product_rule_closed=identity_closed,
        conditional_budget_positive=budget_positive,
        reduced_multiplier_uniformly_enclosed=False,
        transverse_semigroup_certified=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_one_high_fixed_mass_reduction_closed"
            if identity_closed
            else "chapter6_wlc_one_high_fixed_mass_reduction_not_closed"
        ),
    )

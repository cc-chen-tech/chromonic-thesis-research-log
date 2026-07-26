"""Source-specific P2/P4/P6/P8 response boxes for Chapter 5.

The interval engine is shared with Chapter 6, but this module fixes the
physical data to one validated Chapter 5 source.  That boundary prevents a
closed certificate at a different ordered density from being substituted for
the Chapter 5 nematic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    Chapter6ArbMultiplierTaylorND,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    Chapter6ArbP2468BoxCell,
    evaluate_chapter6_arb_p2468_box_cell,
)
from chromonic.chapter6_wlc_arb_p2468_ball import (
    Chapter6ArbP2468BallTube,
    evaluate_chapter6_arb_p2468_ball_tube,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    Chapter6SymmetricFourthFrame,
    chapter6_p2468_anchored_fourth_frame,
)


@dataclass(frozen=True)
class Chapter5WLCLowBallVariationTarget:
    """Directed fourth-response ceiling for the physical low-mode ball."""

    physical_energy_radius: float
    low_response_variation_budget: float
    maximum_uniform_fourth_response: float
    reconstructed_variation_upper: float
    directed_rounding_closed: bool
    finite_low_ball_certified: bool
    continuum_source_enclosed: bool
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCHessianVariationCertificate:
    """Taylor enclosure of the retained-low Hessian variation."""

    physical_energy_radius: float
    low_response_variation_budget: float
    center_cubic_frobenius_upper: float
    uniform_fourth_frobenius_upper: float
    center_cubic_charge_upper: float
    quartic_remainder_charge_upper: float
    total_hessian_variation_upper: float
    remaining_variation_margin_lower: float
    directed_rounding_closed: bool
    center_cubic_certified: bool
    uniform_fourth_certified: bool
    hessian_variation_certified: bool
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCArbLowBallContext:
    """Validated L400 source data needed by every low-ball cell."""

    generator: np.ndarray
    gaunt_matrices: np.ndarray
    interaction_weights: tuple[float, float, float, float]
    target_molecular_density: float
    physical_energy_radius: float
    reference_spectral_gap: float
    source_lambda: float
    root_max_abs_residual: float
    frame: Chapter6SymmetricFourthFrame
    multiplier_taylor: Chapter6ArbMultiplierTaylorND
    affine_multiplier_slopes: tuple[float, float, float, float]
    activity_prefactor: float
    closed: bool
    status: str


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def evaluate_chapter5_wlc_low_ball_variation_target(
    *,
    physical_energy_radius: float,
    low_response_variation_budget: float,
) -> Chapter5WLCLowBallVariationTarget:
    """Compute the legacy downward-rounded ``budget / radius`` scale.

    This scalar was originally introduced as a fourth-response target.  At an
    ordered source the center cubic tensor need not vanish, so ``budget / R``
    is *not* by itself a valid Hessian-variation ceiling.  Use
    :func:`certify_chapter5_wlc_hessian_variation` with a certified center
    cubic tensor and a uniform fourth tensor for the actual Taylor enclosure.
    The legacy scale remains useful for reproducing historical target tables.
    """

    radius = _positive_real(
        physical_energy_radius,
        "physical_energy_radius",
    )
    budget = _positive_real(
        low_response_variation_budget,
        "low_response_variation_budget",
    )
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_FLOOR
        exact_ceiling = Decimal.from_float(budget) / Decimal.from_float(radius)
    ceiling = math.nextafter(float(exact_ceiling), -math.inf)
    reconstructed = math.nextafter(ceiling * radius, math.inf)
    directed = bool(
        math.isfinite(ceiling)
        and ceiling > 0.0
        and math.isfinite(reconstructed)
        and Decimal.from_float(ceiling) * Decimal.from_float(radius)
        <= Decimal.from_float(budget)
    )
    return Chapter5WLCLowBallVariationTarget(
        physical_energy_radius=radius,
        low_response_variation_budget=budget,
        maximum_uniform_fourth_response=ceiling,
        reconstructed_variation_upper=reconstructed,
        directed_rounding_closed=directed,
        finite_low_ball_certified=False,
        continuum_source_enclosed=False,
        closed=directed,
        status=(
            "chapter5_wlc_low_ball_variation_target_closed"
            if directed
            else "chapter5_wlc_low_ball_variation_target_open"
        ),
    )


def certify_chapter5_wlc_hessian_variation(
    *,
    physical_energy_radius: float,
    low_response_variation_budget: float,
    center_cubic_frobenius_upper: float,
    uniform_fourth_frobenius_upper: float,
    center_cubic_certified: bool,
    uniform_fourth_certified: bool,
) -> Chapter5WLCHessianVariationCertificate:
    """Enclose ``sup ||D2 F(x)-D2 F(0)||`` on one energy ball.

    Along ``x=t h``, the fundamental theorem of calculus and one further
    Taylor step give

    ``||D2F(h)-D2F(0)|| <= R C3 + R^2 C4 / 2``,

    where ``C3`` is a source-center Frobenius upper bound for ``D3F`` and
    ``C4`` is a uniform ballwise Frobenius upper bound for ``D4F``.  The
    Frobenius bounds dominate the required multilinear operator norms.
    """

    radius = _positive_real(physical_energy_radius, "physical_energy_radius")
    budget = _positive_real(
        low_response_variation_budget,
        "low_response_variation_budget",
    )
    cubic = _positive_real(
        center_cubic_frobenius_upper,
        "center_cubic_frobenius_upper",
    )
    quartic = _positive_real(
        uniform_fourth_frobenius_upper,
        "uniform_fourth_frobenius_upper",
    )
    if not isinstance(center_cubic_certified, (bool, np.bool_)):
        raise TypeError("center_cubic_certified must be boolean")
    if not isinstance(uniform_fourth_certified, (bool, np.bool_)):
        raise TypeError("uniform_fourth_certified must be boolean")

    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        radius_decimal = Decimal.from_float(radius)
        budget_decimal = Decimal.from_float(budget)
        cubic_charge_decimal = radius_decimal * Decimal.from_float(cubic)
        quartic_charge_decimal = (
            radius_decimal
            * radius_decimal
            * Decimal.from_float(quartic)
            / Decimal(2)
        )
        total_decimal = cubic_charge_decimal + quartic_charge_decimal
        context.rounding = ROUND_FLOOR
        margin_decimal = budget_decimal - total_decimal

    cubic_charge = math.nextafter(float(cubic_charge_decimal), math.inf)
    quartic_charge = math.nextafter(float(quartic_charge_decimal), math.inf)
    total = math.nextafter(float(total_decimal), math.inf)
    margin = math.nextafter(float(margin_decimal), -math.inf)
    directed = bool(
        all(
            math.isfinite(value)
            for value in (cubic_charge, quartic_charge, total, margin)
        )
        and total >= cubic_charge
        and total >= quartic_charge
    )
    certified = bool(
        directed
        and bool(center_cubic_certified)
        and bool(uniform_fourth_certified)
        and margin > 0.0
    )
    return Chapter5WLCHessianVariationCertificate(
        physical_energy_radius=radius,
        low_response_variation_budget=budget,
        center_cubic_frobenius_upper=cubic,
        uniform_fourth_frobenius_upper=quartic,
        center_cubic_charge_upper=cubic_charge,
        quartic_remainder_charge_upper=quartic_charge,
        total_hessian_variation_upper=total,
        remaining_variation_margin_lower=margin,
        directed_rounding_closed=directed,
        center_cubic_certified=bool(center_cubic_certified),
        uniform_fourth_certified=bool(uniform_fourth_certified),
        hessian_variation_certified=certified,
        closed=certified,
        status=(
            "chapter5_wlc_hessian_variation_certified"
            if certified
            else "chapter5_wlc_hessian_variation_open"
        ),
    )


def build_chapter5_wlc_arb_low_ball_context(
    *,
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    target_molecular_density: float,
    physical_energy_radius: float,
    reference_spectral_gap: float,
    source_lambda: float,
    root_max_abs_residual: float,
    multiplier_taylor: Chapter6ArbMultiplierTaylorND,
) -> Chapter5WLCArbLowBallContext:
    """Bind a closed multiplier Taylor jet to one Chapter 5 source."""

    generator_values = np.asarray(generator, dtype=float)
    gaunt_values = np.asarray(gaunt_matrices, dtype=float)
    if (
        generator_values.ndim != 2
        or generator_values.shape[0] != generator_values.shape[1]
        or generator_values.shape[0] < 2
        or np.any(~np.isfinite(generator_values))
    ):
        raise ValueError("generator must be a finite square matrix")
    if gaunt_values.shape != (4, *generator_values.shape) or np.any(
        ~np.isfinite(gaunt_values)
    ):
        raise ValueError("gaunt_matrices must contain four source matrices")
    try:
        weights = tuple(
            _positive_real(value, f"interaction_weights[{index}]")
            for index, value in enumerate(interaction_weights)
        )
    except TypeError as error:
        raise TypeError("interaction_weights must be a sequence") from error
    if len(weights) != 4:
        raise ValueError("interaction_weights must contain four values")
    density = _positive_real(
        target_molecular_density,
        "target_molecular_density",
    )
    radius = _positive_real(physical_energy_radius, "physical_energy_radius")
    gap = _positive_real(reference_spectral_gap, "reference_spectral_gap")
    source_multiplier = _finite_real(source_lambda, "source_lambda")
    residual = _finite_real(root_max_abs_residual, "root_max_abs_residual")
    if residual < 0.0 or residual >= 1e-8:
        raise ValueError("root_max_abs_residual must lie in [0,1e-8)")
    if not isinstance(multiplier_taylor, Chapter6ArbMultiplierTaylorND):
        raise TypeError("multiplier_taylor has the wrong type")
    frame = chapter6_p2468_anchored_fourth_frame()
    if (
        not multiplier_taylor.closed
        or multiplier_taylor.dimension != 4
        or multiplier_taylor.frame != frame
    ):
        raise ValueError("multiplier_taylor must be the closed exact P2468 frame")
    linear = multiplier_taylor.homogeneous_polynomials[0]
    slopes = tuple(
        float(
            linear.coefficient_balls[
                tuple(int(index == axis) for index in range(4))
            ].mid()
        )
        for axis in range(4)
    )
    if any(not math.isfinite(value) for value in slopes):
        raise ValueError("multiplier linear predictor is not finite")

    generator_copy = generator_values.copy()
    gaunt_copy = gaunt_values.copy()
    generator_copy.setflags(write=False)
    gaunt_copy.setflags(write=False)
    return Chapter5WLCArbLowBallContext(
        generator=generator_copy,
        gaunt_matrices=gaunt_copy,
        interaction_weights=weights,
        target_molecular_density=density,
        physical_energy_radius=radius,
        reference_spectral_gap=gap,
        source_lambda=source_multiplier,
        root_max_abs_residual=residual,
        frame=frame,
        multiplier_taylor=multiplier_taylor,
        affine_multiplier_slopes=slopes,
        activity_prefactor=1.0,
        closed=True,
        status="chapter5_wlc_arb_low_ball_context_closed",
    )


def _validated_coordinate_bounds(
    coordinate_bounds: object,
    physical_energy_radius: float,
) -> tuple[tuple[float, float], ...]:
    try:
        raw = tuple(coordinate_bounds)
    except TypeError as error:
        raise TypeError("coordinate_bounds must be a sequence") from error
    if len(raw) != 4:
        raise ValueError("coordinate_bounds must contain four intervals")
    bounds = []
    squared_corner_radius = 0.0
    for interval in raw:
        try:
            lower, upper = tuple(interval)
        except (TypeError, ValueError) as error:
            raise ValueError("coordinate_bounds must contain four intervals") from error
        lower = _finite_real(lower, "coordinate lower bound")
        upper = _finite_real(upper, "coordinate upper bound")
        if lower >= upper:
            raise ValueError("coordinate intervals must have positive width")
        squared_corner_radius += max(abs(lower), abs(upper)) ** 2
        bounds.append((lower, upper))
    if math.sqrt(squared_corner_radius) > math.nextafter(
        physical_energy_radius,
        math.inf,
    ):
        raise ValueError("coordinate box leaves the physical energy radius")
    return tuple(bounds)


def evaluate_chapter5_wlc_arb_low_ball_cell(
    context: Chapter5WLCArbLowBallContext,
    *,
    coordinate_bounds: object,
    lambda_domain_radius: float = 0.01,
    length_cutoff: int = 180,
    precision_bits: int = 128,
    exact_infinite_length: bool = False,
) -> Chapter6ArbP2468BoxCell:
    """Evaluate one Chapter 5 low-mode box with fail-closed source checks."""

    if not isinstance(context, Chapter5WLCArbLowBallContext):
        raise TypeError("context has the wrong type")
    if not context.closed:
        raise ValueError("context must be closed")
    return _evaluate_chapter5_wlc_arb_low_ball_cell_with_radius_limit(
        context,
        coordinate_bounds=coordinate_bounds,
        coordinate_radius_limit=context.physical_energy_radius,
        lambda_domain_radius=lambda_domain_radius,
        length_cutoff=length_cutoff,
        precision_bits=precision_bits,
        exact_infinite_length=exact_infinite_length,
    )


def _evaluate_chapter5_wlc_arb_low_ball_cell_with_radius_limit(
    context: Chapter5WLCArbLowBallContext,
    *,
    coordinate_bounds: object,
    coordinate_radius_limit: float,
    lambda_domain_radius: float,
    length_cutoff: int,
    precision_bits: int,
    exact_infinite_length: bool,
) -> Chapter6ArbP2468BoxCell:
    """Evaluate a source-bound cell inside an explicit rectangular radius."""

    if not isinstance(context, Chapter5WLCArbLowBallContext):
        raise TypeError("context has the wrong type")
    if not context.closed:
        raise ValueError("context must be closed")
    radius_limit = _positive_real(
        coordinate_radius_limit,
        "coordinate_radius_limit",
    )
    bounds = _validated_coordinate_bounds(
        coordinate_bounds,
        radius_limit,
    )
    return evaluate_chapter6_arb_p2468_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=bounds,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=lambda_domain_radius,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=length_cutoff,
        exact_infinite_length=exact_infinite_length,
        precision_bits=precision_bits,
    )


def evaluate_chapter5_wlc_arb_low_ball_tube(
    context: Chapter5WLCArbLowBallContext,
    *,
    mixed_fourth_tensor_target: float,
    quadratic_tensor_ceiling: float,
    initial_counts: tuple[int, int, int, int] = (16, 4, 2, 2),
    maximum_depth: int = 2,
    effect_scales: tuple[float, float, float, float] = (
        1.0,
        1.0,
        1.0,
        1.0,
    ),
    lambda_domain_radius: float = 0.01,
    length_cutoff: int = 180,
    precision_bits: int = 128,
    exact_infinite_length: bool = False,
) -> Chapter6ArbP2468BallTube:
    """Cover the physical Chapter 5 P2468 ball with source-bound cells.

    This adapter deliberately accepts a validated Chapter 5 context rather
    than raw matrices.  It therefore reuses only the generic cover geometry;
    every retained leaf is evaluated at the same L400 Chapter 5 source.
    A returned open tube remains an open scientific gate.
    """

    if not isinstance(context, Chapter5WLCArbLowBallContext):
        raise TypeError("context has the wrong type")
    if not context.closed:
        raise ValueError("context must be closed")

    def evaluate_cell(
        coordinate_bounds: tuple[tuple[float, float], ...],
    ) -> Chapter6ArbP2468BoxCell:
        # The adaptive cover uses boxes intersecting the physical ball.  A
        # boundary box can have corners outside that ball, but it remains in
        # the enclosing four-cube and hence has Euclidean radius at most 2R.
        # The interval engine independently verifies the spectral gap and
        # multiplier Newton image on the entire rectangular superset.
        return _evaluate_chapter5_wlc_arb_low_ball_cell_with_radius_limit(
            context,
            coordinate_bounds=coordinate_bounds,
            coordinate_radius_limit=math.nextafter(
                2.0 * context.physical_energy_radius,
                math.inf,
            ),
            lambda_domain_radius=lambda_domain_radius,
            length_cutoff=length_cutoff,
            precision_bits=precision_bits,
            exact_infinite_length=exact_infinite_length,
        )

    return evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=evaluate_cell,
        physical_energy_radius=context.physical_energy_radius,
        mixed_fourth_tensor_target=mixed_fourth_tensor_target,
        quadratic_tensor_ceiling=quadratic_tensor_ceiling,
        initial_counts=initial_counts,
        maximum_depth=maximum_depth,
        effect_scales=effect_scales,
    )

"""Source-specific P2/P4/P6/P8 response boxes for Chapter 5.

The interval engine is shared with Chapter 6, but this module fixes the
physical data to one validated Chapter 5 source.  That boundary prevents a
closed certificate at a different ordered density from being substituted for
the Chapter 5 nematic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from numbers import Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    Chapter6ArbMultiplierTaylorND,
    evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion_nd,
)
from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _lower_triangle_symmetric_projection,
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
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_fixed_mass_multiplier_majorant,
    evaluate_chapter6_arb_marked_coefficient_perturbation_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_common_jet,
    evaluate_chapter6_arb_quartic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_rectangular_frobenius_upper,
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
class Chapter5WLCHessianFourthCeiling:
    """Directed fourth-tensor ceiling after charging the center cubic term."""

    physical_energy_radius: float
    low_response_variation_budget: float
    center_cubic_frobenius_upper: float
    maximum_uniform_fourth_response: float
    reconstructed_variation_upper: float
    directed_rounding_closed: bool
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


@dataclass(frozen=True)
class Chapter5WLCArbLowBallProjectionCell:
    """Common-multiplier-path projection bridge to the L400 source basis."""

    coordinate_bounds: tuple[tuple[float, float], ...]
    projected_maximum_degree: int
    source_maximum_degree: int
    finite_shell_maximum_degrees: tuple[int, ...]
    direction_count: int
    base_comparison_spectral_upper: float
    maximum_directional_projection_error_upper: float
    projection_error_frobenius_upper: float
    exterior_mass_residual_upper: float
    exterior_susceptibility_upper: float
    full_susceptibility_lower: float
    lambda0_correction_upper: float
    lambda0_domain_margin_lower: float
    positive_fixed_mass_fourth_frobenius_upper: float
    full_fixed_mass_fourth_frobenius_upper: float
    maximum_directional_signed_fixed_mass_correction_upper: float
    signed_fixed_mass_correction_frobenius_upper: float
    projected_total_frobenius_upper: float
    projected_pure_p246_frobenius_upper: float
    projected_mixed_p8_frobenius_upper: float
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    every_block_norm_enclosed: bool
    every_directional_projection_jet_enclosed: bool
    common_multiplier_path_projection_enclosed: bool
    fixed_mass_projection_error_certified: bool
    full_multiplier_root_enclosed: bool
    every_full_multiplier_majorant_enclosed: bool
    full_l400_fixed_mass_tensor_enclosed: bool
    every_signed_multiplier_correction_enclosed: bool
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p2468_box_cell_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.projected_maximum_degree
            == self.finite_shell_maximum_degrees[-1]
            and self.source_maximum_degree > self.projected_maximum_degree
            and self.direction_count == 35
            and self.base_comparison_spectral_upper < 0.0
            and self.maximum_directional_projection_error_upper >= 0.0
            and self.projection_error_frobenius_upper >= 0.0
            and self.exterior_mass_residual_upper >= 0.0
            and self.exterior_susceptibility_upper >= 0.0
            and self.full_susceptibility_lower > 0.0
            and self.lambda0_correction_upper >= 0.0
            and self.lambda0_domain_margin_lower > 0.0
            and self.positive_fixed_mass_fourth_frobenius_upper >= 0.0
            and self.full_fixed_mass_fourth_frobenius_upper >= 0.0
            and self.maximum_directional_signed_fixed_mass_correction_upper
            >= 0.0
            and self.signed_fixed_mass_correction_frobenius_upper >= 0.0
            and self.total_frobenius_upper
            >= self.projected_total_frobenius_upper
            and self.pure_p246_frobenius_upper
            >= self.projected_pure_p246_frobenius_upper
            and self.mixed_p8_frobenius_upper
            >= self.projected_mixed_p8_frobenius_upper
            and self.every_block_norm_enclosed
            and self.every_directional_projection_jet_enclosed
            and self.common_multiplier_path_projection_enclosed
            and (
                (
                    self.fixed_mass_projection_error_certified
                    and self.every_signed_multiplier_correction_enclosed
                )
                or (
                    not self.fixed_mass_projection_error_certified
                    and not self.every_signed_multiplier_correction_enclosed
                )
            )
            and self.aggregate_length_tail_enclosed
            and self.infinite_length_sum_certified
            and self.length_cutoff_removed
            and not self.p2468_ball_tensor_tube_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            in {
                "chapter5_wlc_arb_low_ball_common_path_projection_enclosed",
                "chapter5_wlc_arb_low_ball_signed_fixed_mass_projection_enclosed",
            }
        )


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


def evaluate_chapter5_wlc_hessian_fourth_ceiling(
    *,
    physical_energy_radius: float,
    low_response_variation_budget: float,
    center_cubic_frobenius_upper: float,
) -> Chapter5WLCHessianFourthCeiling:
    """Invert the corrected finite-ball Taylor charge with directed rounding."""

    radius = _positive_real(
        physical_energy_radius,
        "physical_energy_radius",
    )
    budget = _positive_real(
        low_response_variation_budget,
        "low_response_variation_budget",
    )
    cubic = _positive_real(
        center_cubic_frobenius_upper,
        "center_cubic_frobenius_upper",
    )
    with localcontext() as context:
        context.prec = 80
        radius_decimal = Decimal.from_float(radius)
        budget_decimal = Decimal.from_float(budget)
        cubic_decimal = Decimal.from_float(cubic)
        cubic_charge = radius_decimal * cubic_decimal
        remaining = budget_decimal - cubic_charge
        if remaining <= 0:
            raise ValueError(
                "center cubic charge exhausts the low-response budget"
            )
        context.rounding = ROUND_FLOOR
        exact_ceiling = (
            Decimal(2)
            * remaining
            / (radius_decimal * radius_decimal)
        )
        ceiling = math.nextafter(float(exact_ceiling), -math.inf)
        context.rounding = ROUND_CEILING
        reconstructed_decimal = (
            cubic_charge
            + radius_decimal
            * radius_decimal
            * Decimal.from_float(ceiling)
            / Decimal(2)
        )
    reconstructed = math.nextafter(
        float(reconstructed_decimal),
        math.inf,
    )
    directed = bool(
        math.isfinite(ceiling)
        and ceiling > 0.0
        and math.isfinite(reconstructed)
        and reconstructed_decimal <= Decimal.from_float(budget)
    )
    return Chapter5WLCHessianFourthCeiling(
        physical_energy_radius=radius,
        low_response_variation_budget=budget,
        center_cubic_frobenius_upper=cubic,
        maximum_uniform_fourth_response=ceiling,
        reconstructed_variation_upper=reconstructed,
        directed_rounding_closed=directed,
        closed=directed,
        status=(
            "chapter5_wlc_hessian_fourth_ceiling_closed"
            if directed
            else "chapter5_wlc_hessian_fourth_ceiling_open"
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


def evaluate_chapter5_wlc_arb_low_ball_projection_cell(
    context: Chapter5WLCArbLowBallContext,
    projected_cell: Chapter6ArbP2468BoxCell,
    *,
    finite_shell_maximum_degrees: tuple[int, ...] = (
        20,
        40,
        60,
        80,
        100,
    ),
    precision_bits: int = 128,
    evaluate_positive_full_majorant: bool = True,
) -> Chapter5WLCArbLowBallProjectionCell:
    """Bound one projected box's L100--L400 common-path difference.

    The last comparison block contains every source mode above the projected
    cutoff.  Marked positive paths retain all declared finite shells and sum
    every aggregate length before the projection error is reconstructed as a
    complete fourth tensor.

    This holds along the multiplier path enclosed by ``projected_cell``.  It
    does not by itself prove that the full L400 fixed-mass multiplier follows
    the same path.  A separate positive comparison therefore encloses the
    full multiplier root and its fixed-mass fourth response directly.
    ``fixed_mass_projection_error_certified`` remains false because no small
    signed L400-minus-L100 response bound has yet been proved; the direct
    positive bound is rigorous but can be too large for the Taylor budget.
    """

    if not isinstance(context, Chapter5WLCArbLowBallContext):
        raise TypeError("context has the wrong type")
    if not context.closed:
        raise ValueError("context must be closed")
    if not isinstance(projected_cell, Chapter6ArbP2468BoxCell):
        raise TypeError("projected_cell has the wrong type")
    if (
        not projected_cell.closed
        or not projected_cell.infinite_length_sum_certified
        or not projected_cell.length_cutoff_removed
    ):
        raise ValueError(
            "projected_cell must be a closed exact-in-length box"
        )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    if not isinstance(evaluate_positive_full_majorant, bool):
        raise TypeError("evaluate_positive_full_majorant must be boolean")
    try:
        shell_degrees = tuple(int(value) for value in finite_shell_maximum_degrees)
    except TypeError as error:
        raise TypeError(
            "finite_shell_maximum_degrees must be a sequence"
        ) from error
    if (
        not shell_degrees
        or any(value <= 0 or value % 2 for value in shell_degrees)
        or any(
            right <= left
            for left, right in zip(shell_degrees, shell_degrees[1:])
        )
    ):
        raise ValueError(
            "finite shell maximum degrees must be strictly increasing and even"
        )
    source_maximum_degree = 2 * (context.generator.shape[0] - 1)
    projected_maximum_degree = shell_degrees[-1]
    if source_maximum_degree <= projected_maximum_degree:
        raise ValueError("source basis must extend beyond the projected cutoff")
    projected_dimension = projected_maximum_degree // 2 + 1
    if (
        not projected_cell.correlated_common_generator_block_families
        or projected_cell.correlated_common_generator_block_families[0][0].nrows()
        != projected_dimension
    ):
        raise ValueError("projected cell dimension does not match the shell cutoff")

    cuts = (
        0,
        *(degree // 2 + 1 for degree in shell_degrees),
        context.generator.shape[0],
    )
    slices = tuple(
        slice(cuts[index], cuts[index + 1])
        for index in range(len(cuts) - 1)
    )
    generator = _lower_triangle_symmetric_projection(
        context.generator,
        "generator",
    )
    gaunts = tuple(
        _lower_triangle_symmetric_projection(
            matrix,
            f"gaunt_matrices[{index}]",
        )
        for index, matrix in enumerate(context.gaunt_matrices)
    )
    shifted_generator = (
        generator - context.source_lambda * np.eye(len(generator))
    )
    physical_directions = tuple(
        -math.sqrt(weight) * gaunt
        for weight, gaunt in zip(context.interaction_weights, gaunts)
    )
    centered_directions = []
    for direction, slope in zip(
        physical_directions,
        context.affine_multiplier_slopes,
    ):
        centered = direction.copy()
        centered[np.diag_indices_from(centered)] -= slope
        centered_directions.append(centered)

    arb, _, _ = _load_flint()
    predictor_remainder = (
        evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion_nd(
            context.multiplier_taylor,
            context.affine_multiplier_slopes,
            projected_cell.coordinate_balls,
            (arb(0),) * 4,
        )[0]
    )
    predictor_remainder_upper = math.nextafter(
        float(abs(predictor_remainder).upper()),
        math.inf,
    )
    coordinate_uppers = tuple(
        math.nextafter(float(abs(value).upper()), math.inf)
        for value in projected_cell.coordinate_balls
    )
    lambda_shift_upper = projected_cell.lambda_displacement_upper_bound

    block_count = len(slices)
    base = np.zeros((block_count, block_count), dtype=float)
    every_block = True
    for row, row_slice in enumerate(slices):
        spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
            shifted_generator[row_slice, row_slice],
            precision_bits=precision_bits,
        )
        perturbation = math.nextafter(
            predictor_remainder_upper + lambda_shift_upper,
            math.inf,
        )
        for coordinate, direction in zip(
            coordinate_uppers,
            centered_directions,
        ):
            block = evaluate_chapter6_arb_rectangular_frobenius_upper(
                direction[row_slice, row_slice],
                precision_bits=precision_bits,
            )
            perturbation = math.nextafter(
                perturbation + coordinate * block.frobenius_norm_upper,
                math.inf,
            )
            every_block = bool(every_block and block.closed)
        base[row, row] = math.nextafter(
            spectral.maximum_eigenvalue_upper_bound + perturbation,
            math.inf,
        )
        every_block = bool(every_block and spectral.closed)
        for column in range(row):
            column_slice = slices[column]
            source_block = evaluate_chapter6_arb_rectangular_frobenius_upper(
                shifted_generator[row_slice, column_slice],
                precision_bits=precision_bits,
            )
            value = source_block.frobenius_norm_upper
            every_block = bool(every_block and source_block.closed)
            for coordinate, direction in zip(
                coordinate_uppers,
                centered_directions,
            ):
                block = evaluate_chapter6_arb_rectangular_frobenius_upper(
                    direction[row_slice, column_slice],
                    precision_bits=precision_bits,
                )
                value = math.nextafter(
                    value + coordinate * block.frobenius_norm_upper,
                    math.inf,
                )
                every_block = bool(every_block and block.closed)
            base[row, column] = base[column, row] = value

    base_spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        base,
        precision_bits=precision_bits,
    )
    every_block = bool(every_block and base_spectral.closed)
    multiplier_derivatives = (
        projected_cell.multiplier_derivative_frobenius_upper
    )
    activity_upper = math.nextafter(
        float(projected_cell.activity_ball.upper()),
        math.inf,
    )
    density_lower = math.nextafter(
        float(projected_cell.target_molecular_density_ball.lower()),
        0.0,
    )
    directional_jets = []
    physical_block_families = []
    common_block_families = []
    for direction in context.frame.directions:
        norm = math.sqrt(sum(component * component for component in direction))
        coordinates = tuple(component / norm for component in direction)
        physical_direction = sum(
            coordinate * matrix
            for coordinate, matrix in zip(
                coordinates,
                physical_directions,
            )
        )
        physical_blocks = np.zeros((block_count, block_count), dtype=float)
        for row, row_slice in enumerate(slices):
            diagonal = evaluate_chapter6_arb_rectangular_frobenius_upper(
                physical_direction[row_slice, row_slice],
                precision_bits=precision_bits,
            )
            physical_blocks[row, row] = diagonal.frobenius_norm_upper
            every_block = bool(every_block and diagonal.closed)
            for column in range(row):
                column_slice = slices[column]
                block = evaluate_chapter6_arb_rectangular_frobenius_upper(
                    physical_direction[row_slice, column_slice],
                    precision_bits=precision_bits,
                )
                physical_blocks[row, column] = physical_blocks[column, row] = (
                    block.frobenius_norm_upper
                )
                every_block = bool(every_block and block.closed)
        physical_block_families.append(physical_blocks)
        common = []
        for order in range(1, 5):
            matrix = np.zeros((block_count, block_count), dtype=float)
            multiplier_coefficient = math.nextafter(
                multiplier_derivatives[order - 1] / math.factorial(order),
                math.inf,
            )
            if order == 1:
                matrix = physical_blocks.copy()
                for row in range(block_count):
                    matrix[row, row] = math.nextafter(
                        matrix[row, row] + multiplier_coefficient,
                        math.inf,
                    )
            else:
                np.fill_diagonal(matrix, multiplier_coefficient)
            common.append(matrix)
        common_block_families.append(tuple(common))
        directional_jets.append(
            evaluate_chapter6_arb_marked_block_projection_exterior_common_jet(
                base_comparison_matrix=base,
                common_taylor_block_norm_matrices=common,
                endpoint_block_index=0,
                activity_prefactor=activity_upper,
                molecular_density=density_lower,
                precision_bits=precision_bits,
            )
        )

    every_jet = bool(
        len(directional_jets) == context.frame.component_count
        and all(jet.closed for jet in directional_jets)
    )
    directional_uppers = tuple(
        jet.exterior_response_upper for jet in directional_jets
    )
    projection_frobenius = (
        evaluate_chapter6_arb_quartic_magnitude_frobenius_upper(
            directional_uppers,
            frame=context.frame,
            precision_bits=precision_bits,
        )
    )
    exterior_mass = max(
        jet.exterior_mass_coefficient_uppers[0] for jet in directional_jets
    )
    exterior_susceptibility = max(
        jet.exterior_susceptibility_upper for jet in directional_jets
    )
    projected_susceptibility_lower = float(
        projected_cell.lambda_domain_susceptibility_ball.lower()
    )
    full_susceptibility_lower = math.nextafter(
        projected_susceptibility_lower - exterior_susceptibility,
        -math.inf,
    )
    lambda0_correction = (
        math.nextafter(
            exterior_mass / full_susceptibility_lower,
            math.inf,
        )
        if full_susceptibility_lower > 0.0
        else math.inf
    )
    lambda0_margin = math.nextafter(
        min(
            float(projected_cell.lambda_newton_image_ball.lower())
            - float(projected_cell.lambda_domain_ball.lower()),
            float(projected_cell.lambda_domain_ball.upper())
            - float(projected_cell.lambda_newton_image_ball.upper()),
        ),
        -math.inf,
    )
    full_root = bool(
        full_susceptibility_lower > 0.0
        and lambda0_margin > 0.0
        and lambda0_correction < lambda0_margin
    )
    signed_directional_corrections = []
    signed_correction_jets_enclosed = []
    if full_root:
        finite_count = block_count - 1
        finite_base = base[:finite_count, :finite_count]
        for common in common_block_families:
            delta_coefficients = [lambda0_correction]
            final_projected_delta = None
            final_exterior_delta = None
            for coefficient_order in range(1, 5):
                trial_delta = tuple(
                    (
                        *delta_coefficients,
                        *[0.0] * (5 - len(delta_coefficients)),
                    )
                )
                final_projected_delta = (
                    evaluate_chapter6_arb_marked_coefficient_perturbation_jet(
                        base_comparison_matrix=finite_base,
                        common_taylor_block_norm_matrices=tuple(
                            matrix[:finite_count, :finite_count]
                            for matrix in common
                        ),
                        perturbation_coefficient_uppers=trial_delta,
                        endpoint_block_index=0,
                        activity_prefactor=activity_upper,
                        molecular_density=density_lower,
                        precision_bits=precision_bits,
                    )
                )
                perturbed_base = base.copy()
                for row in range(block_count):
                    perturbed_base[row, row] = math.nextafter(
                        perturbed_base[row, row] + trial_delta[0],
                        math.inf,
                    )
                perturbed_common = []
                for order, matrix in enumerate(common, start=1):
                    perturbed = matrix.copy()
                    for row in range(block_count):
                        perturbed[row, row] = math.nextafter(
                            perturbed[row, row] + trial_delta[order],
                            math.inf,
                        )
                    perturbed_common.append(perturbed)
                final_exterior_delta = (
                    evaluate_chapter6_arb_marked_block_projection_exterior_common_jet(
                        base_comparison_matrix=perturbed_base,
                        common_taylor_block_norm_matrices=perturbed_common,
                        endpoint_block_index=0,
                        activity_prefactor=activity_upper,
                        molecular_density=density_lower,
                        precision_bits=precision_bits,
                    )
                )
                known_mass = math.nextafter(
                    final_projected_delta.mass_difference_coefficient_uppers[
                        coefficient_order
                    ]
                    + final_exterior_delta.exterior_mass_coefficient_uppers[
                        coefficient_order
                    ],
                    math.inf,
                )
                delta_coefficients.append(
                    math.nextafter(
                        known_mass / full_susceptibility_lower,
                        math.inf,
                    )
                )

            final_delta = tuple(delta_coefficients)
            final_projected_delta = (
                evaluate_chapter6_arb_marked_coefficient_perturbation_jet(
                    base_comparison_matrix=finite_base,
                    common_taylor_block_norm_matrices=tuple(
                        matrix[:finite_count, :finite_count]
                        for matrix in common
                    ),
                    perturbation_coefficient_uppers=final_delta,
                    endpoint_block_index=0,
                    activity_prefactor=activity_upper,
                    molecular_density=density_lower,
                    precision_bits=precision_bits,
                )
            )
            perturbed_base = base.copy()
            for row in range(block_count):
                perturbed_base[row, row] = math.nextafter(
                    perturbed_base[row, row] + final_delta[0],
                    math.inf,
                )
            perturbed_common = []
            for order, matrix in enumerate(common, start=1):
                perturbed = matrix.copy()
                for row in range(block_count):
                    perturbed[row, row] = math.nextafter(
                        perturbed[row, row] + final_delta[order],
                        math.inf,
                    )
                perturbed_common.append(perturbed)
            final_exterior_delta = (
                evaluate_chapter6_arb_marked_block_projection_exterior_common_jet(
                    base_comparison_matrix=perturbed_base,
                    common_taylor_block_norm_matrices=perturbed_common,
                    endpoint_block_index=0,
                    activity_prefactor=activity_upper,
                    molecular_density=density_lower,
                    precision_bits=precision_bits,
                )
            )
            signed_directional_corrections.append(
                math.nextafter(
                    final_projected_delta.normalized_fixed_mass_difference_upper
                    + final_exterior_delta.exterior_response_upper,
                    math.inf,
                )
            )
            signed_correction_jets_enclosed.append(
                bool(
                    final_projected_delta.closed
                    and final_exterior_delta.closed
                    and len(final_delta) == 5
                    and all(
                        math.isfinite(value) and value >= 0.0
                        for value in final_delta
                    )
                )
            )
    every_signed_correction = bool(
        len(signed_directional_corrections) == context.frame.component_count
        and all(signed_correction_jets_enclosed)
    )
    signed_correction_frobenius = (
        evaluate_chapter6_arb_quartic_magnitude_frobenius_upper(
            tuple(signed_directional_corrections),
            frame=context.frame,
            precision_bits=precision_bits,
        )
        if every_signed_correction
        else math.inf
    )
    multiplier_majorants = (
        tuple(
            evaluate_chapter6_arb_fixed_mass_multiplier_majorant(
                base_comparison_matrix=base,
                physical_direction_block_norm_matrix=physical_blocks,
                activity_prefactor=activity_upper,
                molecular_density=density_lower,
                susceptibility_lower=full_susceptibility_lower,
                precision_bits=precision_bits,
            )
            for physical_blocks in physical_block_families
        )
        if full_root and evaluate_positive_full_majorant
        else ()
    )
    every_multiplier = bool(
        len(multiplier_majorants) == context.frame.component_count
        and all(majorant.closed for majorant in multiplier_majorants)
    )
    positive_fixed_mass_frobenius = (
        evaluate_chapter6_arb_quartic_magnitude_frobenius_upper(
            tuple(
                majorant.normalized_fourth_response_upper
                for majorant in multiplier_majorants
            ),
            frame=context.frame,
            precision_bits=precision_bits,
        )
        if every_multiplier
        else math.inf
    )
    positive_tensor_enclosed = bool(
        full_root
        and every_multiplier
        and math.isfinite(positive_fixed_mass_frobenius)
        and positive_fixed_mass_frobenius >= 0.0
    )
    fixed_mass_projection = bool(
        every_signed_correction
        and math.isfinite(signed_correction_frobenius)
        and signed_correction_frobenius >= 0.0
    )
    full_tensor_enclosed = bool(
        positive_tensor_enclosed or fixed_mass_projection
    )
    if fixed_mass_projection:
        total = math.nextafter(
            projected_cell.total_frobenius_upper
            + signed_correction_frobenius,
            math.inf,
        )
        pure = math.nextafter(
            projected_cell.pure_p246_frobenius_upper
            + signed_correction_frobenius,
            math.inf,
        )
        mixed = math.nextafter(
            projected_cell.mixed_p8_frobenius_upper
            + signed_correction_frobenius,
            math.inf,
        )
    elif full_tensor_enclosed:
        total = positive_fixed_mass_frobenius
        pure = positive_fixed_mass_frobenius
        mixed = positive_fixed_mass_frobenius
    else:
        total = math.inf
        pure = math.inf
        mixed = math.inf
    projection_closed = bool(
        every_block
        and every_jet
        and base_spectral.maximum_eigenvalue_upper_bound < 0.0
        and math.isfinite(projection_frobenius)
        and projection_frobenius >= 0.0
    )
    enclosed = bool(
        projected_cell.closed
        and projection_closed
        and full_tensor_enclosed
        and fixed_mass_projection
    )
    return Chapter5WLCArbLowBallProjectionCell(
        coordinate_bounds=projected_cell.coordinate_bounds,
        projected_maximum_degree=projected_maximum_degree,
        source_maximum_degree=source_maximum_degree,
        finite_shell_maximum_degrees=shell_degrees,
        direction_count=len(directional_jets),
        base_comparison_spectral_upper=(
            base_spectral.maximum_eigenvalue_upper_bound
        ),
        maximum_directional_projection_error_upper=max(directional_uppers),
        projection_error_frobenius_upper=projection_frobenius,
        exterior_mass_residual_upper=exterior_mass,
        exterior_susceptibility_upper=exterior_susceptibility,
        full_susceptibility_lower=full_susceptibility_lower,
        lambda0_correction_upper=lambda0_correction,
        lambda0_domain_margin_lower=lambda0_margin,
        positive_fixed_mass_fourth_frobenius_upper=(
            positive_fixed_mass_frobenius
        ),
        full_fixed_mass_fourth_frobenius_upper=total,
        maximum_directional_signed_fixed_mass_correction_upper=(
            max(signed_directional_corrections)
            if signed_directional_corrections
            else math.inf
        ),
        signed_fixed_mass_correction_frobenius_upper=(
            signed_correction_frobenius
        ),
        projected_total_frobenius_upper=(
            projected_cell.total_frobenius_upper
        ),
        projected_pure_p246_frobenius_upper=(
            projected_cell.pure_p246_frobenius_upper
        ),
        projected_mixed_p8_frobenius_upper=(
            projected_cell.mixed_p8_frobenius_upper
        ),
        total_frobenius_upper=total,
        pure_p246_frobenius_upper=pure,
        mixed_p8_frobenius_upper=mixed,
        every_block_norm_enclosed=every_block,
        every_directional_projection_jet_enclosed=every_jet,
        common_multiplier_path_projection_enclosed=projection_closed,
        fixed_mass_projection_error_certified=fixed_mass_projection,
        full_multiplier_root_enclosed=full_root,
        every_full_multiplier_majorant_enclosed=every_multiplier,
        full_l400_fixed_mass_tensor_enclosed=full_tensor_enclosed,
        every_signed_multiplier_correction_enclosed=(
            every_signed_correction
        ),
        aggregate_length_tail_enclosed=(
            projected_cell.aggregate_length_tail_enclosed
        ),
        infinite_length_sum_certified=(
            projected_cell.infinite_length_sum_certified
        ),
        length_cutoff_removed=projected_cell.length_cutoff_removed,
        p2468_box_cell_enclosed=enclosed,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_arb_low_ball_signed_fixed_mass_projection_enclosed"
            if enclosed
            else "chapter5_wlc_arb_low_ball_common_path_projection_enclosed"
            if projected_cell.closed and projection_closed and full_tensor_enclosed
            else "chapter5_wlc_arb_low_ball_common_path_projection_open"
        ),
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
        maximum_lambda_recentering_steps=2,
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
    projected_maximum_degree: int = 100,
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
    source_maximum_degree = 2 * (context.generator.shape[0] - 1)
    if (
        isinstance(projected_maximum_degree, bool)
        or not isinstance(projected_maximum_degree, int)
        or projected_maximum_degree <= 0
        or projected_maximum_degree % 2
        or projected_maximum_degree >= source_maximum_degree
    ):
        raise ValueError(
            "projected_maximum_degree must be positive, even, and "
            "below the source maximum degree"
        )
    projected_dimension = projected_maximum_degree // 2 + 1
    projected_context = replace(
        context,
        generator=context.generator[
            :projected_dimension,
            :projected_dimension,
        ],
        gaunt_matrices=context.gaunt_matrices[
            :,
            :projected_dimension,
            :projected_dimension,
        ],
    )

    def evaluate_cell(
        coordinate_bounds: tuple[tuple[float, float], ...],
    ) -> Chapter5WLCArbLowBallProjectionCell:
        # The adaptive cover uses boxes intersecting the physical ball.  A
        # boundary box can have corners outside that ball, but it remains in
        # the enclosing four-cube and hence has Euclidean radius at most 2R.
        # The interval engine independently verifies the spectral gap and
        # multiplier Newton image on the entire rectangular superset.
        projected_cell = (
            _evaluate_chapter5_wlc_arb_low_ball_cell_with_radius_limit(
                projected_context,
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
        )
        finite_shell_degrees = tuple(
            degree
            for degree in (20, 40, 60, 80)
            if degree < projected_maximum_degree
        ) + (projected_maximum_degree,)
        return evaluate_chapter5_wlc_arb_low_ball_projection_cell(
            context,
            projected_cell,
            finite_shell_maximum_degrees=finite_shell_degrees,
            precision_bits=precision_bits,
            evaluate_positive_full_majorant=False,
        )

    return evaluate_chapter6_arb_p2468_ball_tube(
        cell_evaluator=evaluate_cell,
        physical_energy_radius=context.physical_energy_radius,
        mixed_fourth_tensor_target=mixed_fourth_tensor_target,
        quadratic_tensor_ceiling=quadratic_tensor_ceiling,
        initial_counts=initial_counts,
        maximum_depth=maximum_depth,
        effect_scales=effect_scales,
        budget_metric="total_frobenius",
    )

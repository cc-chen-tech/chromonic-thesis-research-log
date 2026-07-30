"""Validated fixed-mass response tube on the Chapter 6 P2 segment."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    Chapter6ArbFixedMassP2Jet,
    _arb_matrix_from_binary64,
    _arb_row_sum_norm_bound,
    _finite_mass_from_generator_blocks,
    _generator_coefficient_blocks,
    _lower_triangle_symmetric_projection,
    _outward_float_upper,
    _outward_positive_product,
    _positive_tail_interval,
    _strictly_inside,
    _symmetric_tail_interval,
    evaluate_chapter6_arb_mass_jet_tail,
)


@dataclass(frozen=True)
class Chapter6ArbP2SegmentCell:
    """One parameterized interval-Newton cell on the P2 segment."""

    coordinate_lower: float
    coordinate_upper: float
    coordinate_ball: Any
    lambda_predictor: float
    lambda_domain_ball: Any
    lambda_newton_image_ball: Any
    multiplier_coefficient_balls: tuple[Any, ...]
    substituted_mass_residual_balls: tuple[Any, ...]
    susceptibility_ball: Any
    normalized_fourth_derivative_ball: Any
    diagonal_fourth_derivative_upper_bound: float
    spectral_gap_lower: float
    lambda_interval_newton_enclosed: bool
    susceptibility_positive: bool
    mass_residuals_enclosed: tuple[bool, ...]
    p2_segment_cell_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.lambda_interval_newton_enclosed
            and self.susceptibility_positive
            and all(self.mass_residuals_enclosed)
            and self.p2_segment_cell_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2_segment_cell_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbP2SegmentTube:
    """Complete validated cover of the prescribed P2 energy segment."""

    working_energy_radius: float
    cell_count: int
    cells: tuple[Chapter6ArbP2SegmentCell, ...]
    maximum_diagonal_fourth_derivative_upper_bound: float
    polarization_constant: float
    maximum_multilinear_fourth_derivative_upper_bound: float
    p2_segment_tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    segment_cover_closed: bool
    every_cell_certified: bool
    p2_segment_budget_positive: bool
    p2_segment_tube_enclosed: bool
    source_specific_p2_segment_certified: bool
    source_specific_p2_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.segment_cover_closed
            and self.every_cell_certified
            and self.p2_segment_budget_positive
            and self.p2_segment_tube_enclosed
            and not self.source_specific_p2_segment_certified
            and not self.source_specific_p2_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2_segment_tube_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _closed_float_ball(lower: float, upper: float, arb: Any) -> Any:
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("interval endpoints must be finite and ordered")
    midpoint = 0.5 * (lower + upper)
    radius = math.nextafter(
        max(midpoint - lower, upper - midpoint) + math.ulp(midpoint),
        math.inf,
    )
    result = arb(repr(midpoint), repr(radius))
    if not result.contains(lower) or not result.contains(upper):
        raise RuntimeError("Arb interval construction missed one endpoint")
    return result


def evaluate_chapter6_arb_p2_segment_cell(
    generator: object,
    p2_gaunt_matrix: object,
    interaction_weight: float,
    activity_prefactor: float,
    target_molecular_density: float,
    coordinate_lower: float,
    coordinate_upper: float,
    lambda_predictor: float,
    lambda_domain_radius: float,
    spectral_gap_lower: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
) -> Chapter6ArbP2SegmentCell:
    """Validate one parameterized fixed-mass P2 response cell."""

    weight = _positive_real(interaction_weight, "interaction_weight")
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    target = _positive_real(target_molecular_density, "target_molecular_density")
    domain_radius = _positive_real(lambda_domain_radius, "lambda_domain_radius")
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    lower = float(coordinate_lower)
    upper = float(coordinate_upper)
    predictor = float(lambda_predictor)
    if not all(math.isfinite(value) for value in (lower, upper, predictor)):
        raise ValueError("coordinate endpoints and lambda predictor must be finite")
    if lower >= upper:
        raise ValueError("coordinate cell must have positive width")

    generator_values = np.asarray(generator, dtype=float)
    gaunt_values = np.asarray(p2_gaunt_matrix, dtype=float)
    if (
        generator_values.ndim != 2
        or generator_values.shape[0] != generator_values.shape[1]
        or gaunt_values.shape != generator_values.shape
        or np.any(~np.isfinite(generator_values))
        or np.any(~np.isfinite(gaunt_values))
    ):
        raise ValueError("generator and P2 Gaunt matrix must be finite and square")
    generator_values = _lower_triangle_symmetric_projection(
        generator_values,
        "generator",
    )
    gaunt_values = _lower_triangle_symmetric_projection(
        gaunt_values,
        "P2 Gaunt matrix",
    )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        coordinate_ball = _closed_float_ball(lower, upper, arb)
        predictor_ball = chapter6_enclose_binary64(predictor)
        lambda_domain = predictor_ball + arb(0, repr(domain_radius))
        generator_ball = _arb_matrix_from_binary64(generator_values, arb_mat)
        gaunt_ball = _arb_matrix_from_binary64(gaunt_values, arb_mat)
        p2_direction = gaunt_ball * (-chapter6_enclose_binary64(weight).sqrt())
        parameter_generator = generator_ball + p2_direction * coordinate_ball
        activity_ball = chapter6_enclose_binary64(activity)
        target_ball = chapter6_enclose_binary64(target)
        base_tail = evaluate_chapter6_arb_mass_jet_tail(
            activity_ball=activity_ball,
            spectral_gap_lower=gap,
            generator_coefficient_norm_bounds=(),
            length_cutoff=cutoff,
        )

        domain_blocks = _generator_coefficient_blocks(
            parameter_generator,
            p2_direction,
            (lambda_domain,),
            0,
            arb_mat,
        )
        domain_finite = _finite_mass_from_generator_blocks(
            domain_blocks,
            activity_ball,
            cutoff,
            precision,
            arb,
        )
        domain_susceptibility = (
            domain_finite.susceptibility_ball
            + _positive_tail_interval(base_tail.susceptibility_tail_bound, arb)
        )
        susceptibility_positive = bool(
            float(domain_susceptibility.lower()) > 0.0
        )
        if not susceptibility_positive:
            raise RuntimeError("segment susceptibility interval contains zero")

        predictor_blocks = _generator_coefficient_blocks(
            parameter_generator,
            p2_direction,
            (predictor_ball,),
            0,
            arb_mat,
        )
        predictor_finite = _finite_mass_from_generator_blocks(
            predictor_blocks,
            activity_ball,
            cutoff,
            precision,
            arb,
        )
        predictor_residual = (
            predictor_finite.mass_coefficient_balls[0]
            + _positive_tail_interval(
                base_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )
        lambda_newton = (
            predictor_ball + predictor_residual / domain_susceptibility
        )
        newton_enclosed = _strictly_inside(lambda_newton, lambda_domain)
        if not newton_enclosed:
            raise RuntimeError("segment lambda Newton image left its domain")

        base_blocks = _generator_coefficient_blocks(
            parameter_generator,
            p2_direction,
            (lambda_newton,),
            0,
            arb_mat,
        )
        base_finite = _finite_mass_from_generator_blocks(
            base_blocks,
            activity_ball,
            cutoff,
            precision,
            arb,
        )
        susceptibility = (
            base_finite.susceptibility_ball
            + _positive_tail_interval(base_tail.susceptibility_tail_bound, arb)
        )
        multiplier_coefficients = [lambda_newton]
        residuals = []
        residual_gates = []
        final_finite = base_finite
        final_tail = base_tail
        for order in range(1, 5):
            trial_coefficients = tuple(
                [
                    *multiplier_coefficients,
                    *[arb(0)]
                    * (order + 1 - len(multiplier_coefficients)),
                ]
            )
            trial_blocks = _generator_coefficient_blocks(
                parameter_generator,
                p2_direction,
                trial_coefficients,
                order,
                arb_mat,
            )
            trial_finite = _finite_mass_from_generator_blocks(
                trial_blocks,
                activity_ball,
                cutoff,
                precision,
                arb,
            )
            trial_norms = tuple(
                _arb_row_sum_norm_bound(block, arb)
                for block in trial_blocks[1:]
            )
            trial_tail = evaluate_chapter6_arb_mass_jet_tail(
                activity_ball=activity_ball,
                spectral_gap_lower=gap,
                generator_coefficient_norm_bounds=trial_norms,
                length_cutoff=cutoff,
            )
            known = (
                trial_finite.mass_coefficient_balls[order]
                + _symmetric_tail_interval(
                    trial_tail.mass_coefficient_tail_bounds[order],
                    arb,
                )
            )
            multiplier_coefficients.append(known / susceptibility)
            final_blocks = _generator_coefficient_blocks(
                parameter_generator,
                p2_direction,
                tuple(multiplier_coefficients),
                order,
                arb_mat,
            )
            final_finite = _finite_mass_from_generator_blocks(
                final_blocks,
                activity_ball,
                cutoff,
                precision,
                arb,
            )
            final_norms = tuple(
                _arb_row_sum_norm_bound(block, arb)
                for block in final_blocks[1:]
            )
            final_tail = evaluate_chapter6_arb_mass_jet_tail(
                activity_ball=activity_ball,
                spectral_gap_lower=gap,
                generator_coefficient_norm_bounds=final_norms,
                length_cutoff=cutoff,
            )
            residual = (
                final_finite.mass_coefficient_balls[order]
                + _symmetric_tail_interval(
                    final_tail.mass_coefficient_tail_bounds[order],
                    arb,
                )
            )
            residuals.append(residual)
            residual_gates.append(bool(residual.contains(0)))

        aggregate_fourth = (
            final_finite.aggregate_coefficient_balls[4]
            + _symmetric_tail_interval(
                final_tail.aggregate_coefficient_tail_bounds[4],
                arb,
            )
        )
        transformed = (
            aggregate_fourth
            + target_ball * multiplier_coefficients[4]
        )
        normalized_fourth = math.factorial(4) * transformed / target_ball
        fourth_upper = _outward_float_upper(abs(normalized_fourth))
        cell_certified = bool(
            newton_enclosed
            and susceptibility_positive
            and all(residual_gates)
            and normalized_fourth.is_finite()
            and fourth_upper > 0.0
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbP2SegmentCell(
        coordinate_lower=lower,
        coordinate_upper=upper,
        coordinate_ball=coordinate_ball,
        lambda_predictor=predictor,
        lambda_domain_ball=lambda_domain,
        lambda_newton_image_ball=lambda_newton,
        multiplier_coefficient_balls=tuple(multiplier_coefficients),
        substituted_mass_residual_balls=tuple(residuals),
        susceptibility_ball=susceptibility,
        normalized_fourth_derivative_ball=normalized_fourth,
        diagonal_fourth_derivative_upper_bound=fourth_upper,
        spectral_gap_lower=final_tail.spectral_gap_lower,
        lambda_interval_newton_enclosed=newton_enclosed,
        susceptibility_positive=susceptibility_positive,
        mass_residuals_enclosed=tuple(residual_gates),
        p2_segment_cell_certified=cell_certified,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2_segment_cell_closed"
            if cell_certified
            else "chapter6_arb_p2_segment_cell_not_closed"
        ),
    )


def _polynomial_value(coefficients: tuple[float, ...], value: float) -> float:
    return float(
        sum(
            coefficient * value**order
            for order, coefficient in enumerate(coefficients)
        )
    )


def _polynomial_derivative(coefficients: tuple[float, ...], value: float) -> float:
    return float(
        sum(
            order * coefficient * value ** (order - 1)
            for order, coefficient in enumerate(coefficients[1:], start=1)
        )
    )


def evaluate_chapter6_arb_p2_segment_tube(
    center_jet: Chapter6ArbFixedMassP2Jet,
    generator: object,
    p2_gaunt_matrix: object,
    interaction_weight: float,
    activity_prefactor: float,
    working_energy_radius: float,
    working_spectral_gap_lower: float,
    outward_tensor_variation_allowance: float,
    cell_count: int = 8,
    length_cutoff: int = 200,
    precision_bits: int = 128,
) -> Chapter6ArbP2SegmentTube:
    """Cover the full P2 segment by parameterized interval-Newton cells."""

    if not isinstance(center_jet, Chapter6ArbFixedMassP2Jet):
        raise TypeError("center_jet must be a Chapter6ArbFixedMassP2Jet")
    if not center_jet.closed:
        raise ValueError("center_jet must be closed")
    radius = _positive_real(working_energy_radius, "working_energy_radius")
    gap = _positive_real(
        working_spectral_gap_lower,
        "working_spectral_gap_lower",
    )
    allowance = _positive_real(
        outward_tensor_variation_allowance,
        "outward_tensor_variation_allowance",
    )
    count = _positive_integer(cell_count, "cell_count")
    edges = np.linspace(-radius, radius, count + 1)
    coefficients = tuple(
        float(ball.mid()) for ball in center_jet.multiplier_coefficient_balls
    )
    target = float(center_jet.target_molecular_density_ball.mid())
    cells = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        midpoint = 0.5 * (float(lower) + float(upper))
        predictor = _polynomial_value(coefficients, midpoint)
        slope = abs(_polynomial_derivative(coefficients, midpoint))
        halfwidth = 0.5 * (float(upper) - float(lower))
        initial_domain_radius = max(1e-6, 2.5 * max(1.0, slope) * halfwidth)
        cell = None
        for expansion in range(4):
            try:
                cell = evaluate_chapter6_arb_p2_segment_cell(
                    generator=generator,
                    p2_gaunt_matrix=p2_gaunt_matrix,
                    interaction_weight=interaction_weight,
                    activity_prefactor=activity_prefactor,
                    target_molecular_density=target,
                    coordinate_lower=float(lower),
                    coordinate_upper=float(upper),
                    lambda_predictor=predictor,
                    lambda_domain_radius=initial_domain_radius * 2.0**expansion,
                    spectral_gap_lower=gap,
                    length_cutoff=length_cutoff,
                    precision_bits=precision_bits,
                )
            except RuntimeError:
                continue
            break
        if cell is None:
            raise RuntimeError("P2 segment cell failed every Newton domain")
        cells.append(cell)

    cell_tuple = tuple(cells)
    cover_closed = bool(
        len(cell_tuple) == count
        and math.isclose(cell_tuple[0].coordinate_lower, -radius, abs_tol=1e-15)
        and math.isclose(cell_tuple[-1].coordinate_upper, radius, abs_tol=1e-15)
        and all(
            math.isclose(left.coordinate_upper, right.coordinate_lower, abs_tol=1e-15)
            for left, right in zip(cell_tuple[:-1], cell_tuple[1:])
        )
    )
    every_cell = bool(all(cell.closed for cell in cell_tuple))
    maximum_fourth = max(
        cell.diagonal_fourth_derivative_upper_bound for cell in cell_tuple
    )
    polarization = math.nextafter(4.0**4 / math.factorial(4), math.inf)
    multilinear = _outward_positive_product(polarization, maximum_fourth)
    charge = _outward_positive_product(multilinear, radius)
    remaining = math.nextafter(allowance - charge, -math.inf)
    budget_positive = bool(cover_closed and every_cell and remaining > 0.0)
    segment_certified = bool(budget_positive)
    return Chapter6ArbP2SegmentTube(
        working_energy_radius=radius,
        cell_count=count,
        cells=cell_tuple,
        maximum_diagonal_fourth_derivative_upper_bound=maximum_fourth,
        polarization_constant=polarization,
        maximum_multilinear_fourth_derivative_upper_bound=multilinear,
        p2_segment_tensor_variation_charge=charge,
        outward_tensor_variation_allowance=allowance,
        remaining_outward_allowance=remaining,
        segment_cover_closed=cover_closed,
        every_cell_certified=every_cell,
        p2_segment_budget_positive=budget_positive,
        p2_segment_tube_enclosed=segment_certified,
        source_specific_p2_segment_certified=False,
        source_specific_p2_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2_segment_tube_closed"
            if segment_certified
            else "chapter6_arb_p2_segment_tube_not_closed"
        ),
    )

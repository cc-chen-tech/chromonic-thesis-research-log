"""Validated P2468 fourth-response tensor along the physical P8 fiber."""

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
    Chapter6ArbFixedMassDirectionJet,
    _arb_matrix_from_binary64,
    _arb_row_sum_norm_bound,
    _generator_coefficient_blocks,
    _lower_triangle_symmetric_projection,
    _mass_from_generator_blocks_with_tail,
    _outward_float_upper,
    _positive_tail_interval,
    _strictly_inside,
)
from chromonic.chapter6_wlc_arb_p2_segment import _closed_float_ball
from chromonic.chapter6_wlc_arb_p246_ball import (
    _evaluate_box_direction_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    Chapter6ArbSymmetricFourthTensorND,
    chapter6_symmetric_fourth_frame,
    evaluate_chapter6_arb_symmetric_fourth_tensor_nd,
)


@dataclass(frozen=True)
class Chapter6ArbP2468FiberCell:
    """One interval-Newton P8 base cell with a full P2468 fourth tensor."""

    coordinate_lower: float
    coordinate_upper: float
    coordinate_ball: Any
    lambda_predictor: float
    lambda_domain_ball: Any
    lambda_newton_image_ball: Any
    generator_displacement_upper_bound: float
    lambda_displacement_upper_bound: float
    spectral_gap_lower: float
    susceptibility_ball: Any
    directional_jets: tuple[Chapter6ArbFixedMassDirectionJet, ...]
    tensor: Chapter6ArbSymmetricFourthTensorND
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    lambda_interval_newton_enclosed: bool
    susceptibility_positive: bool
    every_directional_jet_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p2468_fiber_cell_enclosed: bool
    mixed_p8_fiber_cell_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.lambda_interval_newton_enclosed
            and self.susceptibility_positive
            and self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.infinite_length_sum_certified
            and self.length_cutoff_removed
            and self.p2468_fiber_cell_enclosed
            and self.mixed_p8_fiber_cell_enclosed
            and not self.p2468_ball_tensor_tube_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2468_fiber_cell_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbP2468FiberTube:
    """Complete P8 segment cover with P2468 response at every base point."""

    working_energy_radius: float
    cell_count: int
    cells: tuple[Chapter6ArbP2468FiberCell, ...]
    maximum_total_frobenius_upper: float
    maximum_pure_p246_frobenius_upper: float
    maximum_mixed_p8_frobenius_upper: float
    mixed_fourth_tensor_target: float
    mixed_target_margin_factor: float
    p8_fiber_cover_closed: bool
    every_cell_enclosed: bool
    mixed_p8_fiber_budget_positive: bool
    p8_fiber_tensor_tube_enclosed: bool
    mixed_p8_fiber_tensor_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.p8_fiber_cover_closed
            and self.every_cell_enclosed
            and self.mixed_p8_fiber_budget_positive
            and self.p8_fiber_tensor_tube_enclosed
            and self.mixed_p8_fiber_tensor_enclosed
            and not self.p2468_ball_tensor_tube_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2468_fiber_tube_enclosed"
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


def _sector_frobenius_upper(
    component_balls,
    *,
    mixed: bool,
) -> float:
    arb, _, _ = _load_flint()
    squared = arb(0)
    for alpha, component in component_balls.items():
        if (alpha[-1] > 0) != mixed:
            continue
        multiplicity = math.factorial(4) // math.prod(
            math.factorial(entry) for entry in alpha
        )
        upper = arb(abs(component).upper())
        squared += multiplicity * upper**2
    return math.nextafter(float(squared.sqrt().upper()), math.inf)


def _polynomial_value(coefficients: tuple[float, ...], value: float) -> float:
    return float(sum(
        coefficient * value**order
        for order, coefficient in enumerate(coefficients)
    ))


def _polynomial_derivative(
    coefficients: tuple[float, ...],
    value: float,
) -> float:
    return float(sum(
        order * coefficient * value ** (order - 1)
        for order, coefficient in enumerate(coefficients[1:], start=1)
    ))


def evaluate_chapter6_arb_p2468_fiber_cell(
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    activity_prefactor: float,
    target_molecular_density: float,
    coordinate_lower: float,
    coordinate_upper: float,
    lambda_predictor: float,
    lambda_domain_radius: float,
    reference_spectral_gap: float,
    source_lambda: float,
    direction_multiplier_predictors: object,
    precision_bits: int = 128,
) -> Chapter6ArbP2468FiberCell:
    """Enclose the complete P2468 tensor on one P8 parameter interval."""

    activity = _positive_real(activity_prefactor, "activity_prefactor")
    target = _positive_real(
        target_molecular_density,
        "target_molecular_density",
    )
    domain_radius = _positive_real(
        lambda_domain_radius,
        "lambda_domain_radius",
    )
    reference_gap = _positive_real(
        reference_spectral_gap,
        "reference_spectral_gap",
    )
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    lower = float(coordinate_lower)
    upper = float(coordinate_upper)
    predictor = float(lambda_predictor)
    source_multiplier = float(source_lambda)
    if not all(math.isfinite(value) for value in (
        lower,
        upper,
        predictor,
        source_multiplier,
    )):
        raise ValueError("fiber coordinates and multipliers must be finite")
    if lower >= upper:
        raise ValueError("fiber cell must have positive width")

    gaunt_sequence = tuple(gaunt_matrices)
    weight_sequence = tuple(interaction_weights)
    if len(gaunt_sequence) != 4 or len(weight_sequence) != 4:
        raise ValueError("P2468 fiber evaluation requires exactly four modes")
    weights = tuple(
        _positive_real(value, f"interaction_weights[{index}]")
        for index, value in enumerate(weight_sequence)
    )
    generator_values = np.asarray(generator, dtype=float)
    if (
        generator_values.ndim != 2
        or generator_values.shape[0] != generator_values.shape[1]
        or np.any(~np.isfinite(generator_values))
    ):
        raise ValueError("generator must be finite and square")
    generator_values = _lower_triangle_symmetric_projection(
        generator_values,
        "generator",
    )
    projected_gaunts = []
    for index, gaunt_matrix in enumerate(gaunt_sequence):
        values = np.asarray(gaunt_matrix, dtype=float)
        if values.shape != generator_values.shape or np.any(~np.isfinite(values)):
            raise ValueError("every Gaunt matrix must match the generator")
        projected_gaunts.append(
            _lower_triangle_symmetric_projection(
                values,
                f"gaunt_matrices[{index}]",
            )
        )

    frame = chapter6_symmetric_fourth_frame(4)
    predictor_sequence = tuple(direction_multiplier_predictors)
    if len(predictor_sequence) != frame.component_count:
        raise ValueError(
            "direction_multiplier_predictors must match the P2468 frame"
        )
    if any(len(tuple(coefficients)) != 5 for coefficients in predictor_sequence):
        raise ValueError(
            "every direction multiplier predictor must have five coefficients"
        )
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        coordinate_ball = _closed_float_ball(lower, upper, arb)
        generator_ball = _arb_matrix_from_binary64(generator_values, arb_mat)
        direction_matrices = tuple(
            _arb_matrix_from_binary64(values, arb_mat)
            * (-chapter6_enclose_binary64(weight).sqrt())
            for values, weight in zip(projected_gaunts, weights)
        )
        parameter_shift = direction_matrices[-1] * coordinate_ball
        parameter_generator = generator_ball + parameter_shift
        generator_shift_upper = _outward_float_upper(
            _arb_row_sum_norm_bound(parameter_shift, arb)
        )
        predictor_ball = chapter6_enclose_binary64(predictor)
        lambda_domain = predictor_ball + arb(0, repr(domain_radius))
        source_lambda_ball = chapter6_enclose_binary64(source_multiplier)
        lambda_shift_upper = _outward_float_upper(
            abs(lambda_domain - source_lambda_ball)
        )
        cell_gap = math.nextafter(
            reference_gap - generator_shift_upper - lambda_shift_upper,
            -math.inf,
        )
        if cell_gap <= 0.0:
            raise RuntimeError("P8 fiber cell exhausts the reference gap")

        activity_ball = chapter6_enclose_binary64(activity)
        target_ball = chapter6_enclose_binary64(target)
        zero_direction = arb_mat(
            generator_values.shape[0],
            generator_values.shape[1],
        )
        domain_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_direction,
            (lambda_domain,),
            0,
            arb_mat,
        )
        domain_mass, zero_tail = _mass_from_generator_blocks_with_tail(
            domain_blocks,
            activity_ball,
            cell_gap,
            1,
            precision,
            arb,
            True,
            0,
        )
        domain_susceptibility = (
            domain_mass.susceptibility_ball
            + _positive_tail_interval(
                zero_tail.susceptibility_tail_bound,
                arb,
            )
        )
        susceptibility_positive = bool(
            float(domain_susceptibility.lower()) > 0.0
        )
        if not susceptibility_positive:
            raise RuntimeError("P8 fiber susceptibility interval contains zero")

        predictor_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_direction,
            (predictor_ball,),
            0,
            arb_mat,
        )
        predictor_mass, _ = _mass_from_generator_blocks_with_tail(
            predictor_blocks,
            activity_ball,
            cell_gap,
            1,
            precision,
            arb,
            True,
            0,
        )
        predictor_residual = (
            predictor_mass.mass_coefficient_balls[0] - target_ball
        )
        lambda_newton = (
            predictor_ball + predictor_residual / domain_susceptibility
        )
        newton_enclosed = _strictly_inside(lambda_newton, lambda_domain)
        if not newton_enclosed:
            raise RuntimeError(
                "P8 fiber lambda Newton image left its domain"
            )

        base_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_direction,
            (lambda_newton,),
            0,
            arb_mat,
        )
        base_mass, _ = _mass_from_generator_blocks_with_tail(
            base_blocks,
            activity_ball,
            cell_gap,
            1,
            precision,
            arb,
            True,
            0,
        )
        susceptibility = base_mass.susceptibility_ball
        base_residual = base_mass.mass_coefficient_balls[0] - target_ball
        jets = tuple(
            _evaluate_box_direction_jet(
                direction=direction,
                parameter_generator=parameter_generator,
                direction_matrices=direction_matrices,
                predictor_direction_coefficients=tuple(predictor_coefficients),
                lambda_domain=lambda_domain,
                lambda_newton=lambda_newton,
                activity_ball=activity_ball,
                target_ball=target_ball,
                base_tail=zero_tail,
                base_finite=base_mass,
                base_residual=base_residual,
                susceptibility=susceptibility,
                spectral_gap_lower=cell_gap,
                length_cutoff=1,
                precision_bits=precision,
                exact_infinite_length=True,
                infinite_geometric_split_length=0,
                arb=arb,
                arb_mat=arb_mat,
            )
            for direction, predictor_coefficients in zip(
                frame.directions,
                predictor_sequence,
            )
        )
        every_jet = bool(len(jets) == frame.component_count and all(
            jet.closed for jet in jets
        ))
        if not every_jet:
            raise RuntimeError("at least one P2468 fiber jet did not close")
        tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
            tuple(jet.normalized_fourth_derivative_ball for jet in jets),
            dimension=4,
        )
        pure = _sector_frobenius_upper(tensor.component_balls, mixed=False)
        mixed = _sector_frobenius_upper(tensor.component_balls, mixed=True)
        cell_enclosed = bool(
            newton_enclosed
            and susceptibility_positive
            and every_jet
            and tensor.closed
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbP2468FiberCell(
        coordinate_lower=lower,
        coordinate_upper=upper,
        coordinate_ball=coordinate_ball,
        lambda_predictor=predictor,
        lambda_domain_ball=lambda_domain,
        lambda_newton_image_ball=lambda_newton,
        generator_displacement_upper_bound=generator_shift_upper,
        lambda_displacement_upper_bound=lambda_shift_upper,
        spectral_gap_lower=cell_gap,
        susceptibility_ball=susceptibility,
        directional_jets=jets,
        tensor=tensor,
        total_frobenius_upper=tensor.frobenius_norm_upper_bound,
        pure_p246_frobenius_upper=pure,
        mixed_p8_frobenius_upper=mixed,
        lambda_interval_newton_enclosed=newton_enclosed,
        susceptibility_positive=susceptibility_positive,
        every_directional_jet_enclosed=every_jet,
        infinite_length_sum_certified=all(
            jet.infinite_length_sum_certified for jet in jets
        ),
        length_cutoff_removed=all(jet.length_cutoff_removed for jet in jets),
        p2468_fiber_cell_enclosed=cell_enclosed,
        mixed_p8_fiber_cell_enclosed=cell_enclosed,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2468_fiber_cell_enclosed"
            if cell_enclosed
            else "chapter6_arb_p2468_fiber_cell_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_p2468_fiber_tube(
    center_p8_jet: Chapter6ArbFixedMassDirectionJet,
    center_directional_jets: object,
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    activity_prefactor: float,
    working_energy_radius: float,
    reference_spectral_gap: float,
    mixed_fourth_tensor_target: float,
    cell_count: int = 2,
    precision_bits: int = 128,
) -> Chapter6ArbP2468FiberTube:
    """Cover the full physical P8 segment by P2468 tensor cells."""

    if not isinstance(center_p8_jet, Chapter6ArbFixedMassDirectionJet):
        raise TypeError(
            "center_p8_jet must be a Chapter6ArbFixedMassDirectionJet"
        )
    if not center_p8_jet.closed:
        raise ValueError("center_p8_jet must be closed")
    frame = chapter6_symmetric_fourth_frame(4)
    directional_jets = tuple(center_directional_jets)
    if (
        len(directional_jets) != frame.component_count
        or any(
            not isinstance(jet, Chapter6ArbFixedMassDirectionJet)
            or not jet.closed
            for jet in directional_jets
        )
    ):
        raise ValueError(
            "center_directional_jets must contain 35 closed P2468 jets"
        )
    direction_predictors = tuple(
        jet.multiplier_coefficient_balls for jet in directional_jets
    )
    radius = _positive_real(
        working_energy_radius,
        "working_energy_radius",
    )
    gap = _positive_real(
        reference_spectral_gap,
        "reference_spectral_gap",
    )
    target = _positive_real(
        mixed_fourth_tensor_target,
        "mixed_fourth_tensor_target",
    )
    count = _positive_integer(cell_count, "cell_count")
    precision = _positive_integer(precision_bits, "precision_bits")
    coefficients = tuple(
        float(ball.mid())
        for ball in center_p8_jet.multiplier_coefficient_balls
    )
    source_lambda = coefficients[0]
    target_density = float(
        center_p8_jet.target_molecular_density_ball.mid()
    )
    edges = np.linspace(-radius, radius, count + 1)
    cells = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        midpoint = 0.5 * (float(lower) + float(upper))
        predictor = _polynomial_value(coefficients, midpoint)
        slope = abs(_polynomial_derivative(coefficients, midpoint))
        halfwidth = 0.5 * (float(upper) - float(lower))
        initial_domain = max(1e-6, 2.5 * max(1.0, slope) * halfwidth)
        cell = None
        for expansion in range(5):
            try:
                cell = evaluate_chapter6_arb_p2468_fiber_cell(
                    generator=generator,
                    gaunt_matrices=gaunt_matrices,
                    interaction_weights=interaction_weights,
                    activity_prefactor=activity_prefactor,
                    target_molecular_density=target_density,
                    coordinate_lower=float(lower),
                    coordinate_upper=float(upper),
                    lambda_predictor=predictor,
                    lambda_domain_radius=initial_domain * 2.0**expansion,
                    reference_spectral_gap=gap,
                    source_lambda=source_lambda,
                    direction_multiplier_predictors=direction_predictors,
                    precision_bits=precision,
                )
            except RuntimeError:
                continue
            break
        if cell is None:
            raise RuntimeError("P8 fiber cell failed every Newton domain")
        cells.append(cell)

    cell_tuple = tuple(cells)
    cover = bool(
        len(cell_tuple) == count
        and math.isclose(
            cell_tuple[0].coordinate_lower,
            -radius,
            abs_tol=1e-15,
        )
        and math.isclose(
            cell_tuple[-1].coordinate_upper,
            radius,
            abs_tol=1e-15,
        )
        and all(
            math.isclose(
                left.coordinate_upper,
                right.coordinate_lower,
                abs_tol=1e-15,
            )
            for left, right in zip(cell_tuple[:-1], cell_tuple[1:])
        )
    )
    every_cell = bool(all(cell.closed for cell in cell_tuple))
    maximum_total = max(cell.total_frobenius_upper for cell in cell_tuple)
    maximum_pure = max(
        cell.pure_p246_frobenius_upper for cell in cell_tuple
    )
    maximum_mixed = max(
        cell.mixed_p8_frobenius_upper for cell in cell_tuple
    )
    budget = bool(cover and every_cell and maximum_mixed < target)
    return Chapter6ArbP2468FiberTube(
        working_energy_radius=radius,
        cell_count=count,
        cells=cell_tuple,
        maximum_total_frobenius_upper=maximum_total,
        maximum_pure_p246_frobenius_upper=maximum_pure,
        maximum_mixed_p8_frobenius_upper=maximum_mixed,
        mixed_fourth_tensor_target=target,
        mixed_target_margin_factor=float(target / maximum_mixed),
        p8_fiber_cover_closed=cover,
        every_cell_enclosed=every_cell,
        mixed_p8_fiber_budget_positive=budget,
        p8_fiber_tensor_tube_enclosed=budget,
        mixed_p8_fiber_tensor_enclosed=budget,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2468_fiber_tube_enclosed"
            if budget
            else "chapter6_arb_p2468_fiber_tube_not_enclosed"
        ),
    )

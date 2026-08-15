"""Parameterized Arb boxes for the Chapter 6 P2/P4/P6 response."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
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
    _symmetric_tail_interval,
)
from chromonic.chapter6_wlc_arb_p2_segment import _closed_float_ball
from chromonic.chapter6_wlc_arb_p246_center import Chapter6ArbP246CenterTensor
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    Chapter6ArbMultiplierTaylor,
    evaluate_chapter6_arb_multiplier_taylor,
    evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_TENSOR_DIRECTIONS,
    Chapter6ArbSymmetricFourthTensor,
    evaluate_chapter6_arb_symmetric_fourth_tensor,
)


@dataclass(frozen=True)
class Chapter6ArbP246BoxCell:
    """One parameterized interval-Newton box on the P246 base space."""

    coordinate_bounds: tuple[tuple[float, float], ...]
    coordinate_balls: tuple[Any, ...]
    affine_multiplier_slopes: tuple[float, float, float]
    multiplier_taylor_enclosed: bool
    lambda_predictor: float
    lambda_domain_ball: Any
    lambda_newton_image_ball: Any
    generator_displacement_upper_bound: float
    lambda_domain_displacement_upper_bound: float
    spectral_gap_lower: float
    infinite_geometric_split_length: int
    susceptibility_ball: Any
    directional_jets: tuple[Chapter6ArbFixedMassDirectionJet, ...]
    tensor: Chapter6ArbSymmetricFourthTensor
    frobenius_norm_upper_bound: float
    lambda_interval_newton_enclosed: bool
    susceptibility_positive: bool
    every_directional_jet_enclosed: bool
    p246_box_cell_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    p246_ball_tensor_tube_enclosed: bool
    source_specific_p246_ball_certified: bool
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
            and self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.p246_box_cell_enclosed
            and self.infinite_length_sum_certified == self.length_cutoff_removed
            and not self.p246_ball_tensor_tube_enclosed
            and not self.source_specific_p246_ball_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p246_box_cell_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbP246FailedLeaf:
    """One retained cover leaf that did not close at maximum depth."""

    leaf_id: str
    depth: int
    coordinate_bounds: tuple[tuple[float, float], ...]
    failure_reason: str


@dataclass(frozen=True)
class Chapter6ArbP246BallTube:
    """Adaptive box cover of one closed P246 physical energy ball."""

    physical_energy_radius: float
    lambda_domain_radius: float
    exact_infinite_length: bool
    infinite_geometric_split_length: int
    initial_counts: tuple[int, int, int]
    maximum_depth: int
    initial_retained_box_count: int
    retained_leaf_count: int
    cell_ids: tuple[str, ...]
    cell_depths: tuple[int, ...]
    cells: tuple[Chapter6ArbP246BoxCell, ...]
    failed_leaves: tuple[Chapter6ArbP246FailedLeaf, ...]
    maximum_frobenius_norm_upper_bound: float
    tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    cover_ledger_closed: bool
    every_retained_leaf_enclosed: bool
    p246_ball_budget_positive: bool
    p246_ball_tensor_tube_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    source_specific_p246_ball_certified: bool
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
            self.cover_ledger_closed
            and self.every_retained_leaf_enclosed
            and self.p246_ball_budget_positive
            and self.p246_ball_tensor_tube_enclosed
            and self.infinite_length_sum_certified == self.length_cutoff_removed
            and not self.source_specific_p246_ball_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p246_ball_tube_enclosed"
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


def _nonnegative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a nonnegative integer")
    integer = int(value)
    if integer < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return integer


def _validated_coordinate_bounds(
    coordinate_bounds: object,
) -> tuple[tuple[float, float], ...]:
    try:
        raw_bounds = tuple(coordinate_bounds)
    except TypeError as error:
        raise TypeError("coordinate_bounds must be a sequence") from error
    if len(raw_bounds) != 3:
        raise ValueError("coordinate_bounds must contain three positive-width boxes")
    bounds = []
    for raw_bound in raw_bounds:
        try:
            lower_value, upper_value = tuple(raw_bound)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "coordinate_bounds must contain three positive-width boxes"
            ) from error
        lower = float(lower_value)
        upper = float(upper_value)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(
                "coordinate_bounds must contain three positive-width boxes"
            )
        bounds.append((lower, upper))
    return tuple(bounds)


def _generator_blocks_with_predictor(
    generator_ball: Any,
    known_direction_blocks: tuple[Any, ...],
    residual_multiplier_coefficients: tuple[Any, ...],
    order: int,
    arb_mat: Any,
) -> tuple[Any, ...]:
    blocks = []
    for coefficient_order in range(order + 1):
        if coefficient_order == 0:
            known = generator_ball
        else:
            known = known_direction_blocks[coefficient_order]
        block = arb_mat(generator_ball.nrows(), generator_ball.ncols())
        for row in range(generator_ball.nrows()):
            for column in range(generator_ball.ncols()):
                block[row, column] = known[row, column]
            block[row, row] -= residual_multiplier_coefficients[coefficient_order]
        blocks.append(block)
    return tuple(blocks)


def _evaluate_box_direction_jet(
    *,
    direction: tuple[int, int, int],
    parameter_generator: Any,
    direction_matrices: tuple[Any, ...],
    predictor_direction_coefficients: tuple[Any, ...],
    lambda_domain: Any,
    lambda_newton: Any,
    activity_ball: Any,
    target_ball: Any,
    base_tail: Any,
    base_finite: Any,
    base_residual: Any,
    susceptibility: Any,
    spectral_gap_lower: float,
    length_cutoff: int,
    precision_bits: int,
    exact_infinite_length: bool,
    infinite_geometric_split_length: int,
    arb: Any,
    arb_mat: Any,
) -> Chapter6ArbFixedMassDirectionJet:
    norm_ball = arb(sum(entry * entry for entry in direction)).sqrt()
    normalized_coordinate_balls = tuple(arb(entry) / norm_ball for entry in direction)
    direction_ball = arb_mat(parameter_generator.nrows(), parameter_generator.ncols())
    for coordinate_ball, matrix in zip(
        normalized_coordinate_balls,
        direction_matrices,
    ):
        direction_ball += matrix * coordinate_ball
    known_direction_blocks = [
        arb_mat(parameter_generator.nrows(), parameter_generator.ncols())
        for _ in range(5)
    ]
    for row in range(parameter_generator.nrows()):
        for column in range(parameter_generator.ncols()):
            known_direction_blocks[1][row, column] = direction_ball[row, column]
        known_direction_blocks[1][row, row] -= predictor_direction_coefficients[1]
        for order in range(2, 5):
            known_direction_blocks[order][row, row] -= predictor_direction_coefficients[
                order
            ]
    known_direction_blocks = tuple(known_direction_blocks)

    multiplier_coefficients = [lambda_newton]
    residuals = []
    residual_gates = []
    final_finite = base_finite
    final_tail = base_tail
    for order in range(1, 5):
        trial_coefficients = tuple(
            [
                *multiplier_coefficients,
                *[arb(0)] * (order + 1 - len(multiplier_coefficients)),
            ]
        )
        trial_blocks = _generator_blocks_with_predictor(
            parameter_generator,
            known_direction_blocks,
            trial_coefficients,
            order,
            arb_mat,
        )
        trial_finite, trial_tail = _mass_from_generator_blocks_with_tail(
            trial_blocks,
            activity_ball,
            spectral_gap_lower,
            length_cutoff,
            precision_bits,
            arb,
            exact_infinite_length,
            infinite_geometric_split_length,
        )
        known = trial_finite.mass_coefficient_balls[order] + _symmetric_tail_interval(
            trial_tail.mass_coefficient_tail_bounds[order],
            arb,
        )
        multiplier_coefficients.append(known / susceptibility)

        final_blocks = _generator_blocks_with_predictor(
            parameter_generator,
            known_direction_blocks,
            tuple(multiplier_coefficients),
            order,
            arb_mat,
        )
        final_finite, final_tail = _mass_from_generator_blocks_with_tail(
            final_blocks,
            activity_ball,
            spectral_gap_lower,
            length_cutoff,
            precision_bits,
            arb,
            exact_infinite_length,
            infinite_geometric_split_length,
        )
        residual = final_finite.mass_coefficient_balls[
            order
        ] + _symmetric_tail_interval(
            final_tail.mass_coefficient_tail_bounds[order],
            arb,
        )
        residuals.append(residual)
        residual_gates.append(bool(residual.contains(0)))

<<<<<<< HEAD
    aggregate_second = final_finite.aggregate_coefficient_balls[
        2
    ] + _symmetric_tail_interval(
        final_tail.aggregate_coefficient_tail_bounds[2],
        arb,
=======
    aggregate_second = (
        final_finite.aggregate_coefficient_balls[2]
        + _symmetric_tail_interval(
            final_tail.aggregate_coefficient_tail_bounds[2],
            arb,
        )
    )
    transformed_second = (
        aggregate_second
        + target_ball
        * (
            multiplier_coefficients[2]
            + predictor_direction_coefficients[2]
        )
    )
    normalized_second = math.factorial(2) * transformed_second / target_ball
    aggregate_third = (
        final_finite.aggregate_coefficient_balls[3]
        + _symmetric_tail_interval(
            final_tail.aggregate_coefficient_tail_bounds[3],
            arb,
        )
    )
    transformed_third = (
        aggregate_third
        + target_ball
        * (
            multiplier_coefficients[3]
            + predictor_direction_coefficients[3]
        )
    )
    normalized_third = math.factorial(3) * transformed_third / target_ball
    aggregate_fourth = (
        final_finite.aggregate_coefficient_balls[4]
        + _symmetric_tail_interval(
            final_tail.aggregate_coefficient_tail_bounds[4],
            arb,
        )
>>>>>>> ae8ba15b6700e5a5aa81977278bab0f09a3fba67
    )
    transformed_second = aggregate_second + target_ball * (
        multiplier_coefficients[2] + predictor_direction_coefficients[2]
    )
    normalized_second = math.factorial(2) * transformed_second / target_ball
    aggregate_third = final_finite.aggregate_coefficient_balls[
        3
    ] + _symmetric_tail_interval(
        final_tail.aggregate_coefficient_tail_bounds[3],
        arb,
    )
    transformed_third = aggregate_third + target_ball * (
        multiplier_coefficients[3] + predictor_direction_coefficients[3]
    )
    normalized_third = math.factorial(3) * transformed_third / target_ball
    aggregate_fourth = final_finite.aggregate_coefficient_balls[
        4
    ] + _symmetric_tail_interval(
        final_tail.aggregate_coefficient_tail_bounds[4],
        arb,
    )
    transformed = aggregate_fourth + target_ball * (
        multiplier_coefficients[4] + predictor_direction_coefficients[4]
    )
    normalized_fourth = math.factorial(4) * transformed / target_ball
    multiplier_derivatives = tuple(
        math.factorial(order) * coefficient
        for order, coefficient in enumerate(multiplier_coefficients)
    )
    base_mass_enclosed = bool(base_residual.contains(0))
    susceptibility_positive = bool(float(susceptibility.lower()) > 0.0)
    enclosed = bool(
        base_mass_enclosed
        and susceptibility_positive
        and all(residual_gates)
        and normalized_second.is_finite()
        and normalized_third.is_finite()
        and normalized_fourth.is_finite()
    )
    maximum_multiplier_radius = max(
        float(value.rad()) for value in multiplier_coefficients
    )
    maximum_residual_radius = max(
        float(value.rad()) for value in (base_residual, *residuals)
    )
    direction_norm = math.sqrt(sum(entry * entry for entry in direction))
    return Chapter6ArbFixedMassDirectionJet(
        order=4,
        direction_coordinates=tuple(entry / direction_norm for entry in direction),
        length_cutoff=length_cutoff,
        precision_bits=precision_bits,
        spectral_gap_lower=final_tail.spectral_gap_lower,
        infinite_geometric_split_length=infinite_geometric_split_length,
        lambda0_domain_ball=lambda_domain,
        lambda0_newton_image_ball=lambda_newton,
        target_molecular_density_ball=target_ball,
        multiplier_coefficient_balls=tuple(multiplier_coefficients),
        multiplier_derivative_balls=multiplier_derivatives,
        finite_aggregate_coefficient_balls=(final_finite.aggregate_coefficient_balls),
        aggregate_coefficient_tail_bounds=(
            final_tail.aggregate_coefficient_tail_bounds
        ),
        finite_mass_coefficient_balls=final_finite.mass_coefficient_balls,
        mass_coefficient_tail_bounds=final_tail.mass_coefficient_tail_bounds,
        base_mass_residual_ball=base_residual,
        substituted_mass_residual_balls=tuple(residuals),
        all_length_susceptibility_ball=susceptibility,
        normalized_second_derivative_ball=normalized_second,
        normalized_third_derivative_ball=normalized_third,
        normalized_fourth_derivative_ball=normalized_fourth,
        mass_residuals_enclosed=tuple(residual_gates),
        maximum_multiplier_radius=maximum_multiplier_radius,
        maximum_mass_residual_radius=maximum_residual_radius,
        lambda0_interval_newton_enclosed=True,
        base_mass_enclosed=base_mass_enclosed,
        susceptibility_positive=susceptibility_positive,
        fixed_mass_direction_jet_enclosed=enclosed,
        infinite_length_sum_certified=exact_infinite_length,
        length_cutoff_removed=exact_infinite_length,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_direction_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_fixed_mass_direction_jet_closed"
            if enclosed
            else "chapter6_arb_fixed_mass_direction_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_p246_box_cell(
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    activity_prefactor: float,
    target_molecular_density: float,
    coordinate_bounds: object,
    lambda_predictor: float,
    lambda_domain_radius: float,
    reference_spectral_gap: float,
    source_lambda: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    affine_multiplier_slopes: object = (0.0, 0.0, 0.0),
    multiplier_taylor: Chapter6ArbMultiplierTaylor | None = None,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
) -> Chapter6ArbP246BoxCell:
    """Enclose one fixed-mass P246 response box and all fourth derivatives."""

    bounds = _validated_coordinate_bounds(coordinate_bounds)
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    target = _positive_real(target_molecular_density, "target_molecular_density")
    domain_radius = _positive_real(lambda_domain_radius, "lambda_domain_radius")
    reference_gap = _positive_real(
        reference_spectral_gap,
        "reference_spectral_gap",
    )
    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    predictor = float(lambda_predictor)
    source_multiplier = float(source_lambda)
    if not math.isfinite(predictor) or not math.isfinite(source_multiplier):
        raise ValueError("lambda_predictor and source_lambda must be finite")
    try:
        slope_sequence = tuple(affine_multiplier_slopes)
    except TypeError as error:
        raise TypeError("affine_multiplier_slopes must be a sequence") from error
    if len(slope_sequence) != 3:
        raise ValueError("affine_multiplier_slopes must contain three values")
    slopes = tuple(float(value) for value in slope_sequence)
    if any(not math.isfinite(value) for value in slopes):
        raise ValueError("affine_multiplier_slopes must be finite")
    if multiplier_taylor is not None:
        if not isinstance(multiplier_taylor, Chapter6ArbMultiplierTaylor):
            raise TypeError("multiplier_taylor has the wrong type")
        if not multiplier_taylor.closed:
            raise ValueError("multiplier_taylor must be closed")
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be a boolean")
    geometric_split = _nonnegative_integer(
        infinite_geometric_split_length,
        "infinite_geometric_split_length",
    )

    gaunt_sequence = tuple(gaunt_matrices)
    weight_sequence = tuple(interaction_weights)
    if len(gaunt_sequence) != 3 or len(weight_sequence) != 3:
        raise ValueError("P246 box evaluation requires exactly three modes")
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
            raise ValueError("every Gaunt matrix must match the finite generator")
        projected_gaunts.append(
            _lower_triangle_symmetric_projection(
                values,
                f"gaunt_matrices[{index}]",
            )
        )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        coordinate_balls = tuple(
            _closed_float_ball(lower, upper, arb) for lower, upper in bounds
        )
        generator_ball = _arb_matrix_from_binary64(generator_values, arb_mat)
        direction_matrices = tuple(
            _arb_matrix_from_binary64(values, arb_mat)
            * (-chapter6_enclose_binary64(weight).sqrt())
            for values, weight in zip(projected_gaunts, weights)
        )
        centered_direction_matrices = []
        for direction_matrix, slope in zip(direction_matrices, slopes):
            centered = arb_mat(
                generator_values.shape[0],
                generator_values.shape[1],
            )
            for row in range(generator_values.shape[0]):
                for column in range(generator_values.shape[1]):
                    centered[row, column] = direction_matrix[row, column]
                centered[row, row] -= chapter6_enclose_binary64(slope)
            centered_direction_matrices.append(centered)
        centered_direction_matrices = tuple(centered_direction_matrices)
        parameter_shift = arb_mat(
            generator_values.shape[0],
            generator_values.shape[1],
        )
        for coordinate_ball, direction_matrix in zip(
            coordinate_balls,
            centered_direction_matrices,
        ):
            parameter_shift += direction_matrix * coordinate_ball
        if multiplier_taylor is not None:
            zero_direction = (arb(0), arb(0), arb(0))
            predictor_base_coefficients = (
                evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion(
                    multiplier_taylor,
                    slopes,
                    coordinate_balls,
                    zero_direction,
                )
            )
            predictor_base = predictor_base_coefficients[0]
            for row in range(generator_values.shape[0]):
                parameter_shift[row, row] -= predictor_base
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
            raise RuntimeError("P246 box exhausts the reference gap")

        activity_ball = chapter6_enclose_binary64(activity)
        target_ball = chapter6_enclose_binary64(target)
        zero_direction_matrix = arb_mat(
            generator_values.shape[0],
            generator_values.shape[1],
        )
        domain_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_direction_matrix,
            (lambda_domain,),
            0,
            arb_mat,
        )
        domain_finite, base_tail = _mass_from_generator_blocks_with_tail(
            domain_blocks,
            activity_ball,
            cell_gap,
            cutoff,
            precision,
            arb,
            exact_infinite_length,
            geometric_split,
        )
        domain_susceptibility = (
            domain_finite.susceptibility_ball
            + _positive_tail_interval(base_tail.susceptibility_tail_bound, arb)
        )
        susceptibility_positive = bool(float(domain_susceptibility.lower()) > 0.0)
        if not susceptibility_positive:
            raise RuntimeError("P246 box susceptibility interval contains zero")

        predictor_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_direction_matrix,
            (predictor_ball,),
            0,
            arb_mat,
        )
        predictor_finite, _ = _mass_from_generator_blocks_with_tail(
            predictor_blocks,
            activity_ball,
            cell_gap,
            cutoff,
            precision,
            arb,
            exact_infinite_length,
            geometric_split,
        )
        predictor_residual = (
            predictor_finite.mass_coefficient_balls[0]
            + _positive_tail_interval(
                base_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )
        lambda_newton = predictor_ball + predictor_residual / domain_susceptibility
        newton_enclosed = _strictly_inside(lambda_newton, lambda_domain)
        if not newton_enclosed:
            raise RuntimeError(
                "P246 box lambda Newton image left its domain: "
                f"domain={lambda_domain}, image={lambda_newton}, "
                f"residual={predictor_residual}, "
                f"susceptibility={domain_susceptibility}"
            )

        base_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_direction_matrix,
            (lambda_newton,),
            0,
            arb_mat,
        )
        base_finite, _ = _mass_from_generator_blocks_with_tail(
            base_blocks,
            activity_ball,
            cell_gap,
            cutoff,
            precision,
            arb,
            exact_infinite_length,
            geometric_split,
        )
        susceptibility = base_finite.susceptibility_ball + _positive_tail_interval(
            base_tail.susceptibility_tail_bound, arb
        )
        base_residual = (
            base_finite.mass_coefficient_balls[0]
            + _positive_tail_interval(
                base_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )
        directional_jets_list = []
        for direction in CHAPTER6_P246_TENSOR_DIRECTIONS:
            norm = arb(sum(entry * entry for entry in direction)).sqrt()
            normalized_direction = tuple(arb(entry) / norm for entry in direction)
            if multiplier_taylor is None:
                predictor_direction = (arb(0),) * 5
            else:
                predictor_direction = list(
                    evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion(
                        multiplier_taylor,
                        slopes,
                        coordinate_balls,
                        normalized_direction,
                    )
                )
                predictor_direction = tuple(predictor_direction)
            directional_jets_list.append(
                _evaluate_box_direction_jet(
                    direction=direction,
                    parameter_generator=parameter_generator,
                    direction_matrices=centered_direction_matrices,
                    predictor_direction_coefficients=predictor_direction,
                    lambda_domain=lambda_domain,
                    lambda_newton=lambda_newton,
                    activity_ball=activity_ball,
                    target_ball=target_ball,
                    base_tail=base_tail,
                    base_finite=base_finite,
                    base_residual=base_residual,
                    susceptibility=susceptibility,
                    spectral_gap_lower=cell_gap,
                    length_cutoff=cutoff,
                    precision_bits=precision,
                    exact_infinite_length=exact_infinite_length,
                    infinite_geometric_split_length=geometric_split,
                    arb=arb,
                    arb_mat=arb_mat,
                )
            )
        directional_jets = tuple(directional_jets_list)
        every_jet_enclosed = bool(
            len(directional_jets) == 15 and all(jet.closed for jet in directional_jets)
        )
        if not every_jet_enclosed:
            raise RuntimeError("at least one P246 box directional jet did not close")
        tensor = evaluate_chapter6_arb_symmetric_fourth_tensor(
            tuple(jet.normalized_fourth_derivative_ball for jet in directional_jets)
        )
        cell_enclosed = bool(
            newton_enclosed
            and susceptibility_positive
            and every_jet_enclosed
            and tensor.closed
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbP246BoxCell(
        coordinate_bounds=bounds,
        coordinate_balls=coordinate_balls,
        affine_multiplier_slopes=slopes,
        multiplier_taylor_enclosed=bool(
            multiplier_taylor is not None and multiplier_taylor.closed
        ),
        lambda_predictor=predictor,
        lambda_domain_ball=lambda_domain,
        lambda_newton_image_ball=lambda_newton,
        generator_displacement_upper_bound=generator_shift_upper,
        lambda_domain_displacement_upper_bound=lambda_shift_upper,
        spectral_gap_lower=cell_gap,
        infinite_geometric_split_length=geometric_split,
        susceptibility_ball=susceptibility,
        directional_jets=directional_jets,
        tensor=tensor,
        frobenius_norm_upper_bound=tensor.frobenius_norm_upper_bound,
        lambda_interval_newton_enclosed=newton_enclosed,
        susceptibility_positive=susceptibility_positive,
        every_directional_jet_enclosed=every_jet_enclosed,
        p246_box_cell_enclosed=cell_enclosed,
        infinite_length_sum_certified=exact_infinite_length,
        length_cutoff_removed=exact_infinite_length,
        p246_ball_tensor_tube_enclosed=False,
        source_specific_p246_ball_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p246_box_cell_enclosed"
            if cell_enclosed
            else "chapter6_arb_p246_box_cell_not_enclosed"
        ),
    )


def _box_intersects_closed_ball(
    coordinate_bounds: object,
    radius: float,
) -> bool:
    """Decide box-ball intersection exactly for binary64 endpoints."""

    bounds = _validated_coordinate_bounds(coordinate_bounds)
    ball_radius = _positive_real(radius, "radius")
    squared_distance = Fraction(0)
    for lower, upper in bounds:
        if lower <= 0.0 <= upper:
            minimum_absolute = 0.0
        else:
            minimum_absolute = min(abs(lower), abs(upper))
        exact = Fraction.from_float(minimum_absolute)
        squared_distance += exact * exact
    exact_radius = Fraction.from_float(ball_radius)
    return bool(squared_distance <= exact_radius * exact_radius)


def _partition_axis(radius: float, count: int) -> tuple[float, ...]:
    return tuple(-radius + (2.0 * radius * index) / count for index in range(count + 1))


def _split_bounds(
    bounds: tuple[tuple[float, float], ...],
    axis: int,
) -> tuple[
    tuple[tuple[float, float], ...],
    tuple[tuple[float, float], ...],
]:
    lower, upper = bounds[axis]
    midpoint = 0.5 * (lower + upper)
    left = list(bounds)
    right = list(bounds)
    left[axis] = (lower, midpoint)
    right[axis] = (midpoint, upper)
    return tuple(left), tuple(right)


def _direction_effect_scales(
    gaunt_matrices: tuple[object, ...],
    interaction_weights: tuple[float, ...],
    affine_multiplier_slopes: tuple[float, float, float],
) -> tuple[float, float, float]:
    scales = []
    for matrix, weight, slope in zip(
        gaunt_matrices,
        interaction_weights,
        affine_multiplier_slopes,
    ):
        values = np.asarray(matrix, dtype=float)
        direction = -math.sqrt(weight) * values - slope * np.eye(len(values))
        scales.append(float(np.max(np.sum(np.abs(direction), axis=1))))
    return tuple(scales)  # type: ignore[return-value]


def _predict_cell_lambda(
    center: Chapter6ArbP246CenterTensor,
    bounds: tuple[tuple[float, float], ...],
    source_lambda: float,
    lambda_domain_radius: float,
) -> tuple[float, float]:
    del center, bounds
    return source_lambda, lambda_domain_radius


def evaluate_chapter6_arb_p246_ball_tube(
    center: Chapter6ArbP246CenterTensor,
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    activity_prefactor: float,
    target_molecular_density: float,
    physical_energy_radius: float,
    reference_spectral_gap: float,
    source_lambda: float,
    outward_tensor_variation_allowance: float,
    initial_counts: tuple[int, int, int] = (32, 4, 2),
    maximum_depth: int = 4,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    lambda_domain_radius: float = 0.005,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
) -> Chapter6ArbP246BallTube:
    """Adaptively cover the physical P246 ball by certified box cells."""

    if not isinstance(center, Chapter6ArbP246CenterTensor):
        raise TypeError("center must be a Chapter6ArbP246CenterTensor")
    if not center.closed:
        raise ValueError("center must be closed")
    radius = _positive_real(physical_energy_radius, "physical_energy_radius")
    if radius != center.working_energy_radius:
        raise ValueError("physical_energy_radius must match the center certificate")
    allowance = _positive_real(
        outward_tensor_variation_allowance,
        "outward_tensor_variation_allowance",
    )
    reference_gap = _positive_real(
        reference_spectral_gap,
        "reference_spectral_gap",
    )
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    target = _positive_real(target_molecular_density, "target_molecular_density")
    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    source_multiplier = float(source_lambda)
    if not math.isfinite(source_multiplier):
        raise ValueError("source_lambda must be finite")
    domain_radius = _positive_real(
        lambda_domain_radius,
        "lambda_domain_radius",
    )
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be a boolean")
    geometric_split = _nonnegative_integer(
        infinite_geometric_split_length,
        "infinite_geometric_split_length",
    )
    if len(initial_counts) != 3 or any(
        isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
        for value in initial_counts
    ):
        raise ValueError("initial_counts must contain three positive integers")
    counts = tuple(int(value) for value in initial_counts)
    if (
        isinstance(maximum_depth, bool)
        or not isinstance(maximum_depth, Integral)
        or maximum_depth < 0
    ):
        raise ValueError("maximum_depth must be a nonnegative integer")
    depth_limit = int(maximum_depth)
    gaunts = tuple(gaunt_matrices)
    weights = tuple(interaction_weights)
    if len(gaunts) != 3 or len(weights) != 3:
        raise ValueError("P246 ball evaluation requires exactly three modes")
    validated_weights = tuple(
        _positive_real(value, f"interaction_weights[{index}]")
        for index, value in enumerate(weights)
    )
    affine_slopes = tuple(
        float(jet.multiplier_derivative_balls[1].mid())
        for jet in center.directional_jets[:3]
    )
    effect_scales = _direction_effect_scales(
        gaunts,
        validated_weights,
        affine_slopes,
    )
    multiplier_taylor = evaluate_chapter6_arb_multiplier_taylor(center.directional_jets)

    axes = tuple(_partition_axis(radius, count) for count in counts)
    initial_leaves = []
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                bounds = (
                    (axes[0][i], axes[0][i + 1]),
                    (axes[1][j], axes[1][j + 1]),
                    (axes[2][k], axes[2][k + 1]),
                )
                if _box_intersects_closed_ball(bounds, radius):
                    initial_leaves.append((f"{i}.{j}.{k}", 0, bounds))

    queue = list(initial_leaves)
    cells = []
    cell_ids = []
    cell_depths = []
    failed_leaves = []
    cover_ledger_closed = True
    while queue:
        leaf_id, depth, bounds = queue.pop(0)
        predictor, domain_radius = _predict_cell_lambda(
            center,
            bounds,
            source_multiplier,
            domain_radius,
        )
        failure_reason = None
        try:
            cell = evaluate_chapter6_arb_p246_box_cell(
                generator=generator,
                gaunt_matrices=gaunts,
                interaction_weights=validated_weights,
                activity_prefactor=activity,
                target_molecular_density=target,
                coordinate_bounds=bounds,
                lambda_predictor=predictor,
                lambda_domain_radius=domain_radius,
                reference_spectral_gap=reference_gap,
                source_lambda=source_multiplier,
                length_cutoff=cutoff,
                precision_bits=precision,
                affine_multiplier_slopes=affine_slopes,
                multiplier_taylor=multiplier_taylor,
                exact_infinite_length=exact_infinite_length,
                infinite_geometric_split_length=geometric_split,
            )
            prospective_charge = math.nextafter(
                cell.frobenius_norm_upper_bound * radius,
                math.inf,
            )
            if prospective_charge >= allowance:
                failure_reason = "tensor_budget"
            elif not cell.closed:
                failure_reason = "cell_not_closed"
        except (RuntimeError, ValueError) as error:
            cell = None
            failure_reason = f"{type(error).__name__}:{error}"

        if failure_reason is None and cell is not None:
            cells.append(cell)
            cell_ids.append(leaf_id)
            cell_depths.append(depth)
            continue
        if depth >= depth_limit:
            failed_leaves.append(
                Chapter6ArbP246FailedLeaf(
                    leaf_id=leaf_id,
                    depth=depth,
                    coordinate_bounds=bounds,
                    failure_reason=str(failure_reason),
                )
            )
            continue

        widths = tuple(upper - lower for lower, upper in bounds)
        split_axis = max(
            range(3),
            key=lambda axis: effect_scales[axis] * widths[axis],
        )
        children = _split_bounds(bounds, split_axis)
        retained_children = tuple(
            child for child in children if _box_intersects_closed_ball(child, radius)
        )
        if not retained_children:
            cover_ledger_closed = False
            failed_leaves.append(
                Chapter6ArbP246FailedLeaf(
                    leaf_id=leaf_id,
                    depth=depth,
                    coordinate_bounds=bounds,
                    failure_reason="geometry:no retained child",
                )
            )
            continue
        for child_index, child in enumerate(retained_children):
            queue.append((f"{leaf_id}/{child_index}", depth + 1, child))

    retained_leaf_count = len(cells) + len(failed_leaves)
    every_leaf_enclosed = bool(
        retained_leaf_count > 0
        and not failed_leaves
        and all(cell.closed for cell in cells)
    )
    if cells:
        maximum_frobenius = max(cell.frobenius_norm_upper_bound for cell in cells)
        charge = math.nextafter(maximum_frobenius * radius, math.inf)
        remaining = math.nextafter(allowance - charge, -math.inf)
    else:
        maximum_frobenius = math.inf
        charge = math.inf
        remaining = -math.inf
    budget_positive = bool(every_leaf_enclosed and remaining > 0.0)
    tube_enclosed = bool(
        cover_ledger_closed and every_leaf_enclosed and budget_positive
    )
    return Chapter6ArbP246BallTube(
        physical_energy_radius=radius,
        lambda_domain_radius=domain_radius,
        exact_infinite_length=exact_infinite_length,
        infinite_geometric_split_length=geometric_split,
        initial_counts=counts,
        maximum_depth=depth_limit,
        initial_retained_box_count=len(initial_leaves),
        retained_leaf_count=retained_leaf_count,
        cell_ids=tuple(cell_ids),
        cell_depths=tuple(cell_depths),
        cells=tuple(cells),
        failed_leaves=tuple(failed_leaves),
        maximum_frobenius_norm_upper_bound=maximum_frobenius,
        tensor_variation_charge=charge,
        outward_tensor_variation_allowance=allowance,
        remaining_outward_allowance=remaining,
        cover_ledger_closed=cover_ledger_closed,
        every_retained_leaf_enclosed=every_leaf_enclosed,
        p246_ball_budget_positive=budget_positive,
        p246_ball_tensor_tube_enclosed=tube_enclosed,
        infinite_length_sum_certified=exact_infinite_length,
        length_cutoff_removed=exact_infinite_length,
        source_specific_p246_ball_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p246_ball_tube_enclosed"
            if tube_enclosed
            else "chapter6_arb_p246_ball_tube_not_enclosed"
        ),
    )

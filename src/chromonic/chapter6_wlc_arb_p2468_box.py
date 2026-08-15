"""One validated four-dimensional P2468 fixed-mass response box."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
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
    _symmetric_tail_interval,
    _strictly_inside,
)
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    Chapter6ArbMultiplierTaylorND,
    evaluate_chapter6_arb_directional_taylor_frobenius_upper,
    evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion_nd,
)
from chromonic.chapter6_wlc_arb_p2_segment import _closed_float_ball
from chromonic.chapter6_wlc_arb_p246_ball import (
    _evaluate_box_direction_jet,
    _generator_blocks_with_predictor,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    Chapter6ArbSymmetricFourthTensorND,
    Chapter6SymmetricFourthFrame,
    evaluate_chapter6_arb_symmetric_fourth_tensor_nd,
)
from chromonic.chapter6_wlc_correlated_response import (
    Chapter6ArbCorrelatedOneHighTensor,
    Chapter6ArbCorrelatedTwoHighQuadraticTensor,
    evaluate_chapter6_arb_correlated_one_high_tensor,
    evaluate_chapter6_arb_correlated_two_high_quadratic_tensor,
)


@dataclass(frozen=True)
class Chapter6ArbP2468BoxCell:
    """One interval-Newton box with all P2468 fourth-response components."""

    coordinate_bounds: tuple[tuple[float, float], ...]
    coordinate_balls: tuple[Any, ...]
    affine_multiplier_slopes: tuple[float, ...]
    lambda_predictor: float
    lambda_domain_ball: Any
    lambda_newton_image_ball: Any
    generator_displacement_upper_bound: float
    lambda_displacement_upper_bound: float
    spectral_gap_lower: float
    infinite_geometric_split_length: int
    lambda_domain_susceptibility_ball: Any
    susceptibility_ball: Any
    activity_ball: Any
    target_molecular_density_ball: Any
    correlated_common_generator_block_families: tuple[
        tuple[Any, Any, Any, Any],
        ...,
    ]
    directional_jets: tuple[Chapter6ArbFixedMassDirectionJet, ...]
    multiplier_derivative_frobenius_upper: tuple[
        float,
        float,
        float,
        float,
    ]
    tensor: Chapter6ArbSymmetricFourthTensorND
    total_frobenius_upper: float
    pure_p246_frobenius_upper: float
    mixed_p8_frobenius_upper: float
    lambda_interval_newton_enclosed: bool
    susceptibility_positive: bool
    every_directional_jet_enclosed: bool
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    multiplier_taylor_enclosed: bool
    multiplier_derivative_tensors_enclosed: bool
    correlated_common_paths_enclosed: bool
    p2468_box_cell_enclosed: bool
    mixed_p8_box_tensor_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.lambda_interval_newton_enclosed
            and float(self.lambda_domain_susceptibility_ball.lower()) > 0.0
            and self.susceptibility_positive
            and self.every_directional_jet_enclosed
            and self.tensor.closed
            and self.aggregate_length_tail_enclosed
            and self.infinite_length_sum_certified == self.length_cutoff_removed
            and self.multiplier_taylor_enclosed
            and self.multiplier_derivative_tensors_enclosed
            and self.correlated_common_paths_enclosed
            and self.p2468_box_cell_enclosed
            and self.mixed_p8_box_tensor_enclosed
            and not self.p2468_ball_tensor_tube_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2468_box_cell_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbP2468CorrelatedBoxCell:
    """Box retaining the common directions needed by one correlated tensor."""

    coordinate_bounds: tuple[tuple[float, float], ...]
    coordinate_balls: tuple[Any, ...]
    affine_multiplier_slopes: tuple[float, ...]
    lambda_predictor: float
    lambda_domain_ball: Any
    lambda_newton_image_ball: Any
    generator_displacement_upper_bound: float
    lambda_displacement_upper_bound: float
    spectral_gap_lower: float
    infinite_geometric_split_length: int
    susceptibility_ball: Any
    activity_ball: Any
    target_molecular_density_ball: Any
    correlated_common_generator_block_families: tuple[tuple[Any, ...], ...]
    directional_jets: tuple[Any, ...]
    precision_bits: int
    common_derivative_order: int
    lambda_interval_newton_enclosed: bool
    susceptibility_positive: bool
    every_correlated_directional_jet_enclosed: bool
    aggregate_length_tail_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    multiplier_taylor_enclosed: bool
    correlated_common_paths_enclosed: bool
    p2468_correlated_box_cell_enclosed: bool
    p2468_full_box_tensor_enclosed: bool
    p2468_ball_tensor_tube_enclosed: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def direction_count(self) -> int:
        return len(self.directional_jets)

    @property
    def closed(self) -> bool:
        expected = 10 if self.common_derivative_order == 2 else 20
        return bool(
            self.common_derivative_order in (2, 3)
            and self.direction_count == expected
            and len(self.correlated_common_generator_block_families)
            == expected
            and all(
                len(blocks) == self.common_derivative_order + 1
                for blocks in self.correlated_common_generator_block_families
            )
            and all(jet.closed for jet in self.directional_jets)
            and self.lambda_interval_newton_enclosed
            and self.susceptibility_positive
            and self.every_correlated_directional_jet_enclosed
            and self.aggregate_length_tail_enclosed
            and self.infinite_length_sum_certified == self.length_cutoff_removed
            and self.multiplier_taylor_enclosed
            and self.correlated_common_paths_enclosed
            and self.p2468_correlated_box_cell_enclosed
            and not self.p2468_full_box_tensor_enclosed
            and not self.p2468_ball_tensor_tube_enclosed
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_p2468_correlated_box_cell_enclosed"
        )


@dataclass(frozen=True)
class Chapter6ArbCorrelatedDirectionPath:
    """One fixed-mass common path through a requested derivative order."""

    common_derivative_order: int
    generator_coefficient_blocks: tuple[Any, ...]
    multiplier_coefficient_balls: tuple[Any, ...]
    substituted_mass_residual_balls: tuple[Any, ...]
    normalized_second_derivative_ball: Any
    spectral_gap_lower: float
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    base_mass_enclosed: bool
    susceptibility_positive: bool
    mass_residuals_enclosed: tuple[bool, ...]
    correlated_direction_path_enclosed: bool

    @property
    def closed(self) -> bool:
        return bool(
            self.common_derivative_order == 2
            and len(self.generator_coefficient_blocks) == 3
            and len(self.multiplier_coefficient_balls) == 3
            and len(self.substituted_mass_residual_balls) == 2
            and self.normalized_second_derivative_ball.is_finite()
            and self.base_mass_enclosed
            and self.susceptibility_positive
            and all(self.mass_residuals_enclosed)
            and self.correlated_direction_path_enclosed
            and self.infinite_length_sum_certified
            == self.length_cutoff_removed
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _validated_bounds(
    coordinate_bounds: object,
) -> tuple[tuple[float, float], ...]:
    try:
        raw = tuple(coordinate_bounds)
    except TypeError as error:
        raise TypeError("coordinate_bounds must be a sequence") from error
    if len(raw) != 4:
        raise ValueError("coordinate_bounds must contain four boxes")
    result = []
    for bound in raw:
        try:
            lower, upper = tuple(bound)
        except (TypeError, ValueError) as error:
            raise ValueError("coordinate_bounds must contain four boxes") from error
        lower = float(lower)
        upper = float(upper)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError("every coordinate box must have positive width")
        result.append((lower, upper))
    return tuple(result)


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


def _evaluate_quadratic_correlated_direction_path(
    *,
    direction: tuple[int, ...],
    parameter_generator: Any,
    direction_matrices: tuple[Any, ...],
    predictor_direction_coefficients: tuple[Any, ...],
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
) -> Chapter6ArbCorrelatedDirectionPath:
    norm_ball = arb(sum(entry * entry for entry in direction)).sqrt()
    normalized = tuple(arb(entry) / norm_ball for entry in direction)
    direction_ball = arb_mat(
        parameter_generator.nrows(),
        parameter_generator.ncols(),
    )
    for coordinate, matrix in zip(normalized, direction_matrices):
        direction_ball += matrix * coordinate
    known_blocks = [
        arb_mat(parameter_generator.nrows(), parameter_generator.ncols())
        for _ in range(3)
    ]
    for row in range(parameter_generator.nrows()):
        for column in range(parameter_generator.ncols()):
            known_blocks[1][row, column] = direction_ball[row, column]
        known_blocks[1][row, row] -= predictor_direction_coefficients[1]
        known_blocks[2][row, row] -= predictor_direction_coefficients[2]

    multiplier_coefficients = [lambda_newton]
    residuals = []
    residual_gates = []
    final_blocks = ()
    for order in range(1, 3):
        trial_coefficients = tuple(
            [
                *multiplier_coefficients,
                *[arb(0)] * (order + 1 - len(multiplier_coefficients)),
            ]
        )
        trial_blocks = _generator_blocks_with_predictor(
            parameter_generator,
            tuple(known_blocks),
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
        known = (
            trial_finite.mass_coefficient_balls[order]
            + _symmetric_tail_interval(
                trial_tail.mass_coefficient_tail_bounds[order],
                arb,
            )
        )
        multiplier_coefficients.append(known / susceptibility)
        final_blocks = _generator_blocks_with_predictor(
            parameter_generator,
            tuple(known_blocks),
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
        residual = (
            final_finite.mass_coefficient_balls[order]
            + _symmetric_tail_interval(
                final_tail.mass_coefficient_tail_bounds[order],
                arb,
            )
        )
        residuals.append(residual)
        residual_gates.append(bool(residual.contains(0)))

    base_enclosed = bool(base_residual.contains(0))
    susceptibility_positive = bool(float(susceptibility.lower()) > 0.0)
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
    enclosed = bool(
        base_enclosed
        and susceptibility_positive
        and all(residual_gates)
        and len(final_blocks) == 3
        and normalized_second.is_finite()
    )
    return Chapter6ArbCorrelatedDirectionPath(
        common_derivative_order=2,
        generator_coefficient_blocks=tuple(final_blocks),
        multiplier_coefficient_balls=tuple(multiplier_coefficients),
        substituted_mass_residual_balls=tuple(residuals),
        normalized_second_derivative_ball=normalized_second,
        spectral_gap_lower=float(final_tail.spectral_gap_lower),
        infinite_length_sum_certified=exact_infinite_length,
        length_cutoff_removed=exact_infinite_length,
        base_mass_enclosed=base_enclosed,
        susceptibility_positive=susceptibility_positive,
        mass_residuals_enclosed=tuple(residual_gates),
        correlated_direction_path_enclosed=enclosed,
    )


def _evaluate_chapter6_arb_p2468_box_cell(
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    activity_prefactor: float,
    target_molecular_density: float,
    coordinate_bounds: object,
    lambda_predictor: float,
    lambda_domain_radius: float,
    maximum_lambda_recentering_steps: int,
    reference_spectral_gap: float,
    source_lambda: float,
    affine_multiplier_slopes: object,
    multiplier_taylor: Chapter6ArbMultiplierTaylorND,
    frame: Chapter6SymmetricFourthFrame,
    length_cutoff: int = 200,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
    precision_bits: int = 128,
    correlated_only: bool = False,
    correlated_common_derivative_order: int = 3,
    generator_entrywise_radius: object | None = None,
    additional_generator_norm_uncertainty: float = 0.0,
    target_molecular_density_radius: float = 0.0,
) -> Chapter6ArbP2468BoxCell | Chapter6ArbP2468CorrelatedBoxCell:
    """Enclose one all-length P2468 full or correlated response box."""

    bounds = _validated_bounds(coordinate_bounds)
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    target = _positive_real(
        target_molecular_density,
        "target_molecular_density",
    )
    if (
        isinstance(target_molecular_density_radius, bool)
        or not isinstance(target_molecular_density_radius, Real)
    ):
        raise TypeError(
            "target_molecular_density_radius must be a finite "
            "nonnegative real scalar"
        )
    target_radius = float(target_molecular_density_radius)
    if (
        not math.isfinite(target_radius)
        or target_radius < 0.0
        or target_radius >= target
    ):
        raise ValueError(
            "target_molecular_density_radius must be finite, nonnegative, "
            "and smaller than target_molecular_density"
        )
    domain_radius = _positive_real(
        lambda_domain_radius,
        "lambda_domain_radius",
    )
    reference_gap = _positive_real(
        reference_spectral_gap,
        "reference_spectral_gap",
    )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    if (
        isinstance(length_cutoff, bool)
        or not isinstance(length_cutoff, int)
        or length_cutoff <= 0
    ):
        raise ValueError("length_cutoff must be a positive integer")
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be boolean")
    if not isinstance(correlated_only, bool):
        raise TypeError("correlated_only must be boolean")
    if (
        isinstance(maximum_lambda_recentering_steps, bool)
        or not isinstance(maximum_lambda_recentering_steps, int)
        or maximum_lambda_recentering_steps < 0
    ):
        raise ValueError(
            "maximum_lambda_recentering_steps must be a nonnegative integer"
        )
    if (
        isinstance(correlated_common_derivative_order, bool)
        or not isinstance(correlated_common_derivative_order, int)
        or correlated_common_derivative_order not in (2, 3)
    ):
        raise ValueError(
            "correlated_common_derivative_order must be two or three"
        )
    if (
        isinstance(infinite_geometric_split_length, bool)
        or not isinstance(infinite_geometric_split_length, int)
        or infinite_geometric_split_length < 0
    ):
        raise ValueError(
            "infinite_geometric_split_length must be a nonnegative integer"
        )
    if not isinstance(multiplier_taylor, Chapter6ArbMultiplierTaylorND):
        raise TypeError("multiplier_taylor has the wrong type")
    if not multiplier_taylor.closed:
        raise ValueError("multiplier_taylor must be closed")
    if not isinstance(frame, Chapter6SymmetricFourthFrame):
        raise TypeError("frame has the wrong type")
    if frame.dimension != 4 or not frame.exact_frame_certified:
        raise ValueError("frame must be an exact four-dimensional frame")
    if multiplier_taylor.frame != frame:
        raise ValueError("multiplier_taylor and frame must agree")

    gaunts = tuple(gaunt_matrices)
    raw_weights = tuple(interaction_weights)
    raw_slopes = tuple(affine_multiplier_slopes)
    if len(gaunts) != 4 or len(raw_weights) != 4 or len(raw_slopes) != 4:
        raise ValueError("P2468 box data must contain four modes")
    weights = tuple(
        _positive_real(value, f"interaction_weights[{index}]")
        for index, value in enumerate(raw_weights)
    )
    slopes = tuple(float(value) for value in raw_slopes)
    if any(not math.isfinite(value) for value in slopes):
        raise ValueError("affine_multiplier_slopes must be finite")
    predictor = float(lambda_predictor)
    source_multiplier = float(source_lambda)
    if not math.isfinite(predictor) or not math.isfinite(source_multiplier):
        raise ValueError("lambda predictors must be finite")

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
    if generator_entrywise_radius is None:
        generator_radii = np.zeros_like(generator_values)
    else:
        generator_radii = np.asarray(generator_entrywise_radius, dtype=float)
        if (
            generator_radii.shape != generator_values.shape
            or np.any(~np.isfinite(generator_radii))
            or np.any(generator_radii < 0.0)
        ):
            raise ValueError(
                "generator_entrywise_radius must be a finite nonnegative "
                "matrix matching the generator"
            )
        generator_radii = _lower_triangle_symmetric_projection(
            generator_radii,
            "generator_entrywise_radius",
        )
    if (
        isinstance(additional_generator_norm_uncertainty, bool)
        or not isinstance(additional_generator_norm_uncertainty, Real)
    ):
        raise TypeError(
            "additional_generator_norm_uncertainty must be a finite "
            "nonnegative real scalar"
        )
    additional_generator_uncertainty = float(
        additional_generator_norm_uncertainty
    )
    if (
        not math.isfinite(additional_generator_uncertainty)
        or additional_generator_uncertainty < 0.0
    ):
        raise ValueError(
            "additional_generator_norm_uncertainty must be a finite "
            "nonnegative real scalar"
        )
    projected_gaunts = []
    for index, gaunt in enumerate(gaunts):
        values = np.asarray(gaunt, dtype=float)
        if values.shape != generator_values.shape or np.any(~np.isfinite(values)):
            raise ValueError("every Gaunt matrix must match the generator")
        projected_gaunts.append(
            _lower_triangle_symmetric_projection(
                values,
                f"gaunt_matrices[{index}]",
            )
        )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        coordinate_balls = tuple(
            _closed_float_ball(lower, upper, arb)
            for lower, upper in bounds
        )
        generator_ball = _arb_matrix_from_binary64(generator_values, arb_mat)
        for row in range(generator_values.shape[0]):
            for column in range(generator_values.shape[1]):
                generator_ball[row, column] += arb(
                    0,
                    repr(float(generator_radii[row, column])),
                )
        direction_matrices = tuple(
            _arb_matrix_from_binary64(values, arb_mat)
            * (-chapter6_enclose_binary64(weight).sqrt())
            for values, weight in zip(projected_gaunts, weights)
        )
        centered_matrices = []
        for direction, slope in zip(direction_matrices, slopes):
            centered = arb_mat(
                generator_values.shape[0],
                generator_values.shape[1],
            )
            for row in range(generator_values.shape[0]):
                for column in range(generator_values.shape[1]):
                    centered[row, column] = direction[row, column]
                centered[row, row] -= chapter6_enclose_binary64(slope)
            centered_matrices.append(centered)
        centered_matrices = tuple(centered_matrices)

        parameter_shift = arb_mat(
            generator_values.shape[0],
            generator_values.shape[1],
        )
        for coordinate, direction in zip(coordinate_balls, centered_matrices):
            parameter_shift += direction * coordinate
        zero_direction = (arb(0),) * 4
        predictor_base_coefficients = (
            evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion_nd(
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
        generator_shift_upper = math.nextafter(
            _outward_float_upper(
                _arb_row_sum_norm_bound(parameter_shift, arb)
            )
            + float(np.max(np.sum(generator_radii, axis=1)))
            + additional_generator_uncertainty,
            math.inf,
        )

        source_lambda_ball = chapter6_enclose_binary64(source_multiplier)
        activity_ball = chapter6_enclose_binary64(activity)
        if target_radius > 0.0:
            target_ball = _closed_float_ball(
                target - target_radius,
                target + target_radius,
                arb,
            )
        else:
            target_ball = chapter6_enclose_binary64(target)
        zero_matrix = arb_mat(
            generator_values.shape[0],
            generator_values.shape[1],
        )
        predictor_center = predictor
        for recentering_step in range(maximum_lambda_recentering_steps + 1):
            predictor_ball = chapter6_enclose_binary64(predictor_center)
            lambda_domain = predictor_ball + arb(0, repr(domain_radius))
            lambda_shift_upper = _outward_float_upper(
                abs(lambda_domain - source_lambda_ball)
            )
            cell_gap = math.nextafter(
                reference_gap - generator_shift_upper - lambda_shift_upper,
                -math.inf,
            )
            if cell_gap <= 0.0:
                raise RuntimeError("P2468 box exhausts the reference gap")

            domain_blocks = _generator_coefficient_blocks(
                parameter_generator,
                zero_matrix,
                (lambda_domain,),
                0,
                arb_mat,
            )
            domain_mass, zero_tail = _mass_from_generator_blocks_with_tail(
                domain_blocks,
                activity_ball,
                cell_gap,
                length_cutoff,
                precision_bits,
                arb,
                exact_infinite_length,
                infinite_geometric_split_length,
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
                raise RuntimeError("P2468 box susceptibility contains zero")

            predictor_blocks = _generator_coefficient_blocks(
                parameter_generator,
                zero_matrix,
                (predictor_ball,),
                0,
                arb_mat,
            )
            predictor_mass, _ = _mass_from_generator_blocks_with_tail(
                predictor_blocks,
                activity_ball,
                cell_gap,
                length_cutoff,
                precision_bits,
                arb,
                exact_infinite_length,
                infinite_geometric_split_length,
            )
            predictor_residual = (
                predictor_mass.mass_coefficient_balls[0]
                + _positive_tail_interval(
                    zero_tail.mass_coefficient_tail_bounds[0],
                    arb,
                )
                - target_ball
            )
            lambda_newton = (
                predictor_ball + predictor_residual / domain_susceptibility
            )
            newton_enclosed = _strictly_inside(
                lambda_newton,
                lambda_domain,
            )
            if newton_enclosed:
                predictor = predictor_center
                break
            if recentering_step == maximum_lambda_recentering_steps:
                raise RuntimeError(
                    "P2468 box lambda Newton image left its domain: "
                    f"domain={lambda_domain}, image={lambda_newton}, "
                    "domain_bounds="
                    f"({float(lambda_domain.lower()):.17g},"
                    f"{float(lambda_domain.upper()):.17g}), "
                    "image_bounds="
                    f"({float(lambda_newton.lower()):.17g},"
                    f"{float(lambda_newton.upper()):.17g}), "
                    f"recentering_steps={recentering_step}, "
                    f"residual={predictor_residual}, "
                    f"susceptibility={domain_susceptibility}"
                )
            predictor_center = float(lambda_newton.mid())

        base_blocks = _generator_coefficient_blocks(
            parameter_generator,
            zero_matrix,
            (lambda_newton,),
            0,
            arb_mat,
        )
        base_mass, _ = _mass_from_generator_blocks_with_tail(
            base_blocks,
            activity_ball,
            cell_gap,
            length_cutoff,
            precision_bits,
            arb,
            exact_infinite_length,
            infinite_geometric_split_length,
        )
        susceptibility = (
            base_mass.susceptibility_ball
            + _positive_tail_interval(
                zero_tail.susceptibility_tail_bound,
                arb,
            )
        )
        base_residual = (
            base_mass.mass_coefficient_balls[0]
            + _positive_tail_interval(
                zero_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )

        jets = []
        actual_multiplier_coefficients = []
        correlated_block_families = {}
        cubic_frame = chapter6_p2468_anchored_cubic_frame()
        quadratic_frame = chapter6_p2468_anchored_quadratic_frame()
        correlated_frame = (
            quadratic_frame
            if correlated_only and correlated_common_derivative_order == 2
            else cubic_frame
        )
        correlated_directions = set(correlated_frame.directions)
        evaluated_directions = (
            correlated_frame.directions if correlated_only else frame.directions
        )
        for direction in evaluated_directions:
            norm = arb(sum(entry * entry for entry in direction)).sqrt()
            normalized_direction = tuple(
                arb(entry) / norm for entry in direction
            )
            predictor_direction = (
                evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion_nd(
                    multiplier_taylor,
                    slopes,
                    coordinate_balls,
                    normalized_direction,
                )
            )
            if correlated_only and correlated_common_derivative_order == 2:
                path = _evaluate_quadratic_correlated_direction_path(
                    direction=direction,
                    parameter_generator=parameter_generator,
                    direction_matrices=centered_matrices,
                    predictor_direction_coefficients=predictor_direction,
                    lambda_newton=lambda_newton,
                    activity_ball=activity_ball,
                    target_ball=target_ball,
                    base_tail=zero_tail,
                    base_finite=base_mass,
                    base_residual=base_residual,
                    susceptibility=susceptibility,
                    spectral_gap_lower=cell_gap,
                    length_cutoff=length_cutoff,
                    precision_bits=precision_bits,
                    exact_infinite_length=exact_infinite_length,
                    infinite_geometric_split_length=(
                        infinite_geometric_split_length
                    ),
                    arb=arb,
                    arb_mat=arb_mat,
                )
                jets.append(path)
                correlated_block_families[direction] = (
                    path.generator_coefficient_blocks
                )
                continue
            jet = _evaluate_box_direction_jet(
                direction=direction,
                parameter_generator=parameter_generator,
                direction_matrices=centered_matrices,
                predictor_direction_coefficients=predictor_direction,
                lambda_domain=lambda_domain,
                lambda_newton=lambda_newton,
                activity_ball=activity_ball,
                target_ball=target_ball,
                base_tail=zero_tail,
                base_finite=base_mass,
                base_residual=base_residual,
                susceptibility=susceptibility,
                spectral_gap_lower=cell_gap,
                length_cutoff=length_cutoff,
                precision_bits=precision_bits,
                exact_infinite_length=exact_infinite_length,
                infinite_geometric_split_length=(
                    infinite_geometric_split_length
                ),
                arb=arb,
                arb_mat=arb_mat,
            )
            jets.append(jet)
            actual_multiplier_coefficients.append(tuple(
                predictor_direction[order]
                + jet.multiplier_coefficient_balls[order]
                for order in range(1, 5)
            ))
            if direction in correlated_directions:
                direction_ball = arb_mat(
                    parameter_generator.nrows(),
                    parameter_generator.ncols(),
                )
                for coordinate_ball, matrix in zip(
                    normalized_direction,
                    centered_matrices,
                ):
                    direction_ball += matrix * coordinate_ball
                known_direction_blocks = [
                    arb_mat(
                        parameter_generator.nrows(),
                        parameter_generator.ncols(),
                    )
                    for _ in range(4)
                ]
                for row in range(parameter_generator.nrows()):
                    for column in range(parameter_generator.ncols()):
                        known_direction_blocks[1][row, column] = (
                            direction_ball[row, column]
                        )
                    known_direction_blocks[1][row, row] -= (
                        predictor_direction[1]
                    )
                    for order in range(2, 4):
                        known_direction_blocks[order][row, row] -= (
                            predictor_direction[order]
                        )
                correlated_block_families[direction] = (
                    _generator_blocks_with_predictor(
                        parameter_generator,
                        tuple(known_direction_blocks),
                        tuple(jet.multiplier_coefficient_balls[:4]),
                        3,
                        arb_mat,
                    )
                )
        directional_jets = tuple(jets)
        expected_direction_count = (
            correlated_frame.component_count
            if correlated_only
            else frame.component_count
        )
        every_jet = bool(
            len(directional_jets) == expected_direction_count
            and all(jet.closed for jet in directional_jets)
        )
        if not every_jet:
            raise RuntimeError("at least one P2468 box jet did not close")
        ordered_correlated_blocks = tuple(
            correlated_block_families[direction]
            for direction in correlated_frame.directions
        )
        correlated_paths_enclosed = bool(
            len(ordered_correlated_blocks)
            == correlated_frame.component_count
            and all(
                len(blocks) == correlated_common_derivative_order + 1
                and all(
                    block.nrows() == parameter_generator.nrows()
                    and block.ncols() == parameter_generator.ncols()
                    for block in blocks
                )
                for blocks in ordered_correlated_blocks
            )
        )
        correlated_enclosed = bool(
            newton_enclosed
            and susceptibility_positive
            and every_jet
            and correlated_paths_enclosed
        )
        if not correlated_only:
            multiplier_derivative_bounds = (
                evaluate_chapter6_arb_directional_taylor_frobenius_upper(
                    tuple(
                        tuple(
                            coefficients[order]
                            for coefficients in actual_multiplier_coefficients
                        )
                        for order in range(4)
                    ),
                    frame,
                )
            )
            multiplier_derivatives_enclosed = bool(
                all(
                    math.isfinite(bound) and bound > 0.0
                    for bound in multiplier_derivative_bounds
                )
            )
            tensor = evaluate_chapter6_arb_symmetric_fourth_tensor_nd(
                tuple(
                    jet.normalized_fourth_derivative_ball
                    for jet in directional_jets
                ),
                frame=frame,
            )
            pure = _sector_frobenius_upper(
                tensor.component_balls,
                mixed=False,
            )
            mixed = _sector_frobenius_upper(
                tensor.component_balls,
                mixed=True,
            )
            enclosed = bool(correlated_enclosed and tensor.closed)
    finally:
        ctx.prec = previous

    aggregate_tail_enclosed = bool(
        every_jet
        and all(jet.spectral_gap_lower > 0.0 for jet in directional_jets)
    )
    infinite_length_sum_certified = all(
        jet.infinite_length_sum_certified for jet in directional_jets
    )
    length_cutoff_removed = all(
        jet.length_cutoff_removed for jet in directional_jets
    )
    if correlated_only:
        return Chapter6ArbP2468CorrelatedBoxCell(
            coordinate_bounds=bounds,
            coordinate_balls=coordinate_balls,
            affine_multiplier_slopes=slopes,
            lambda_predictor=predictor,
            lambda_domain_ball=lambda_domain,
            lambda_newton_image_ball=lambda_newton,
            generator_displacement_upper_bound=generator_shift_upper,
            lambda_displacement_upper_bound=lambda_shift_upper,
            spectral_gap_lower=cell_gap,
            infinite_geometric_split_length=infinite_geometric_split_length,
            susceptibility_ball=susceptibility,
            activity_ball=activity_ball,
            target_molecular_density_ball=target_ball,
            correlated_common_generator_block_families=(
                ordered_correlated_blocks
            ),
            directional_jets=directional_jets,
            precision_bits=precision_bits,
            common_derivative_order=correlated_common_derivative_order,
            lambda_interval_newton_enclosed=newton_enclosed,
            susceptibility_positive=susceptibility_positive,
            every_correlated_directional_jet_enclosed=every_jet,
            aggregate_length_tail_enclosed=aggregate_tail_enclosed,
            infinite_length_sum_certified=infinite_length_sum_certified,
            length_cutoff_removed=length_cutoff_removed,
            multiplier_taylor_enclosed=multiplier_taylor.closed,
            correlated_common_paths_enclosed=correlated_paths_enclosed,
            p2468_correlated_box_cell_enclosed=correlated_enclosed,
            p2468_full_box_tensor_enclosed=False,
            p2468_ball_tensor_tube_enclosed=False,
            finite_low_tensor_certified=False,
            continuum_source_enclosed=False,
            continuum_coercivity=False,
            status=(
                "chapter6_arb_p2468_correlated_box_cell_enclosed"
                if correlated_enclosed
                else "chapter6_arb_p2468_correlated_box_cell_not_enclosed"
            ),
        )

    return Chapter6ArbP2468BoxCell(
        coordinate_bounds=bounds,
        coordinate_balls=coordinate_balls,
        affine_multiplier_slopes=slopes,
        lambda_predictor=predictor,
        lambda_domain_ball=lambda_domain,
        lambda_newton_image_ball=lambda_newton,
        generator_displacement_upper_bound=generator_shift_upper,
        lambda_displacement_upper_bound=lambda_shift_upper,
        spectral_gap_lower=cell_gap,
        infinite_geometric_split_length=infinite_geometric_split_length,
        lambda_domain_susceptibility_ball=domain_susceptibility,
        susceptibility_ball=susceptibility,
        activity_ball=activity_ball,
        target_molecular_density_ball=target_ball,
        correlated_common_generator_block_families=(
            ordered_correlated_blocks
        ),
        directional_jets=directional_jets,
        multiplier_derivative_frobenius_upper=(
            multiplier_derivative_bounds
        ),
        tensor=tensor,
        total_frobenius_upper=tensor.frobenius_norm_upper_bound,
        pure_p246_frobenius_upper=pure,
        mixed_p8_frobenius_upper=mixed,
        lambda_interval_newton_enclosed=newton_enclosed,
        susceptibility_positive=susceptibility_positive,
        every_directional_jet_enclosed=every_jet,
        aggregate_length_tail_enclosed=aggregate_tail_enclosed,
        infinite_length_sum_certified=infinite_length_sum_certified,
        length_cutoff_removed=length_cutoff_removed,
        multiplier_taylor_enclosed=multiplier_taylor.closed,
        multiplier_derivative_tensors_enclosed=(
            multiplier_derivatives_enclosed
        ),
        correlated_common_paths_enclosed=correlated_paths_enclosed,
        p2468_box_cell_enclosed=enclosed,
        mixed_p8_box_tensor_enclosed=enclosed,
        p2468_ball_tensor_tube_enclosed=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2468_box_cell_enclosed"
            if enclosed
            else "chapter6_arb_p2468_box_cell_not_enclosed"
        ),
    )


def evaluate_chapter6_arb_p2468_box_cell(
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
    affine_multiplier_slopes: object,
    multiplier_taylor: Chapter6ArbMultiplierTaylorND,
    frame: Chapter6SymmetricFourthFrame,
    length_cutoff: int = 200,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
    precision_bits: int = 128,
    maximum_lambda_recentering_steps: int = 0,
    generator_entrywise_radius: object | None = None,
    additional_generator_norm_uncertainty: float = 0.0,
    target_molecular_density_radius: float = 0.0,
) -> Chapter6ArbP2468BoxCell:
    """Enclose all 35 fourth-response directions on one P2468 box."""

    result = _evaluate_chapter6_arb_p2468_box_cell(
        generator=generator,
        gaunt_matrices=gaunt_matrices,
        interaction_weights=interaction_weights,
        activity_prefactor=activity_prefactor,
        target_molecular_density=target_molecular_density,
        coordinate_bounds=coordinate_bounds,
        lambda_predictor=lambda_predictor,
        lambda_domain_radius=lambda_domain_radius,
        maximum_lambda_recentering_steps=maximum_lambda_recentering_steps,
        reference_spectral_gap=reference_spectral_gap,
        source_lambda=source_lambda,
        affine_multiplier_slopes=affine_multiplier_slopes,
        multiplier_taylor=multiplier_taylor,
        frame=frame,
        length_cutoff=length_cutoff,
        exact_infinite_length=exact_infinite_length,
        infinite_geometric_split_length=infinite_geometric_split_length,
        precision_bits=precision_bits,
        correlated_only=False,
        generator_entrywise_radius=generator_entrywise_radius,
        additional_generator_norm_uncertainty=(
            additional_generator_norm_uncertainty
        ),
        target_molecular_density_radius=target_molecular_density_radius,
    )
    if not isinstance(result, Chapter6ArbP2468BoxCell):
        raise RuntimeError("full P2468 box evaluation returned the wrong type")
    return result


def evaluate_chapter6_arb_p2468_correlated_box_cell(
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
    affine_multiplier_slopes: object,
    multiplier_taylor: Chapter6ArbMultiplierTaylorND,
    frame: Chapter6SymmetricFourthFrame,
    length_cutoff: int = 200,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
    precision_bits: int = 128,
    maximum_lambda_recentering_steps: int = 0,
    common_derivative_order: int = 3,
    generator_entrywise_radius: object | None = None,
    additional_generator_norm_uncertainty: float = 0.0,
    target_molecular_density_radius: float = 0.0,
) -> Chapter6ArbP2468CorrelatedBoxCell:
    """Enclose the common paths needed by a correlated response tensor."""

    result = _evaluate_chapter6_arb_p2468_box_cell(
        generator=generator,
        gaunt_matrices=gaunt_matrices,
        interaction_weights=interaction_weights,
        activity_prefactor=activity_prefactor,
        target_molecular_density=target_molecular_density,
        coordinate_bounds=coordinate_bounds,
        lambda_predictor=lambda_predictor,
        lambda_domain_radius=lambda_domain_radius,
        maximum_lambda_recentering_steps=maximum_lambda_recentering_steps,
        reference_spectral_gap=reference_spectral_gap,
        source_lambda=source_lambda,
        affine_multiplier_slopes=affine_multiplier_slopes,
        multiplier_taylor=multiplier_taylor,
        frame=frame,
        length_cutoff=length_cutoff,
        exact_infinite_length=exact_infinite_length,
        infinite_geometric_split_length=infinite_geometric_split_length,
        precision_bits=precision_bits,
        correlated_only=True,
        correlated_common_derivative_order=common_derivative_order,
        generator_entrywise_radius=generator_entrywise_radius,
        additional_generator_norm_uncertainty=(
            additional_generator_norm_uncertainty
        ),
        target_molecular_density_radius=target_molecular_density_radius,
    )
    if not isinstance(result, Chapter6ArbP2468CorrelatedBoxCell):
        raise RuntimeError(
            "correlated P2468 box evaluation returned the wrong type"
        )
    return result


def evaluate_chapter6_arb_p2468_correlated_high_cell(
    cell: Chapter6ArbP2468BoxCell | Chapter6ArbP2468CorrelatedBoxCell,
    *,
    high_direction_ball: object,
) -> Chapter6ArbCorrelatedOneHighTensor:
    """Enclose one high direction over a checked P2468 base cell."""

    if not isinstance(
        cell,
        (Chapter6ArbP2468BoxCell, Chapter6ArbP2468CorrelatedBoxCell),
    ):
        raise TypeError("cell must be a closed P2468 box cell")
    if not cell.closed:
        raise ValueError("cell must be closed")
    if not cell.correlated_common_paths_enclosed:
        raise ValueError("cell correlated common paths must be enclosed")
    if (
        isinstance(cell, Chapter6ArbP2468CorrelatedBoxCell)
        and cell.common_derivative_order != 3
    ):
        raise ValueError("one-high response requires cubic common paths")
    return evaluate_chapter6_arb_correlated_one_high_tensor(
        common_generator_block_families=(
            cell.correlated_common_generator_block_families
        ),
        high_direction_ball=high_direction_ball,
        activity_ball=cell.activity_ball,
        molecular_density_ball=cell.target_molecular_density_ball,
        spectral_gap_lower=cell.spectral_gap_lower,
        frame=chapter6_p2468_anchored_cubic_frame(),
        precision_bits=(
            cell.precision_bits
            if isinstance(cell, Chapter6ArbP2468CorrelatedBoxCell)
            else cell.directional_jets[0].precision_bits
        ),
    )


def evaluate_chapter6_arb_p2468_correlated_two_high_cell(
    cell: Chapter6ArbP2468BoxCell | Chapter6ArbP2468CorrelatedBoxCell,
    *,
    first_high_direction_ball: object,
    second_high_direction_ball: object,
) -> Chapter6ArbCorrelatedTwoHighQuadraticTensor:
    """Enclose ``T(h,k,.,.)`` over one checked P2468 base cell."""

    if not isinstance(
        cell,
        (Chapter6ArbP2468BoxCell, Chapter6ArbP2468CorrelatedBoxCell),
    ):
        raise TypeError("cell must be a closed P2468 box cell")
    if not cell.closed:
        raise ValueError("cell must be closed")
    if not cell.correlated_common_paths_enclosed:
        raise ValueError("cell correlated common paths must be enclosed")
    return evaluate_chapter6_arb_correlated_two_high_quadratic_tensor(
        common_generator_block_families=(
            cell.correlated_common_generator_block_families
        ),
        first_high_direction_ball=first_high_direction_ball,
        second_high_direction_ball=second_high_direction_ball,
        activity_ball=cell.activity_ball,
        molecular_density_ball=cell.target_molecular_density_ball,
        spectral_gap_lower=cell.spectral_gap_lower,
        certified_mass_susceptibility_ball=(
            cell.susceptibility_ball / cell.target_molecular_density_ball
        ),
        precision_bits=(
            cell.precision_bits
            if isinstance(cell, Chapter6ArbP2468CorrelatedBoxCell)
            else cell.directional_jets[0].precision_bits
        ),
    )

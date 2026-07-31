"""Fixed-mass fourth jets for interval-valued Chapter 6 directions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    CHAPTER6_ARB_LAMBDA0_NEWTON_RADIUS,
    _arb_matrix_from_binary64,
    _generator_coefficient_blocks,
    _lower_triangle_symmetric_projection,
    _mass_from_generator_blocks_with_tail,
    _positive_real,
    _positive_tail_interval,
    _spectral_gap_over_lambda_ball,
    _strictly_inside,
    _symmetric_tail_interval,
)


@dataclass(frozen=True)
class Chapter6ArbFixedMassMatrixDirectionJet:
    """Validated fourth jet for every matrix in one Arb direction box."""

    length_cutoff: int
    precision_bits: int
    spectral_gap_lower: float
    generator_coefficient_blocks: tuple[Any, ...]
    multiplier_coefficient_balls: tuple[Any, ...]
    multiplier_derivative_balls: tuple[Any, ...]
    substituted_mass_residual_balls: tuple[Any, ...]
    normalized_second_derivative_ball: Any
    normalized_third_derivative_ball: Any
    normalized_fourth_derivative_ball: Any
    mass_susceptibility_ball: Any
    mass_susceptibility_lower: float
    lambda0_interval_newton_enclosed: bool
    base_generator_interval_certified: bool
    base_mass_enclosed: bool
    susceptibility_positive: bool
    mass_residuals_enclosed: tuple[bool, ...]
    direction_matrix_interval_certified: bool
    fixed_mass_matrix_direction_jet_enclosed: bool
    infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.length_cutoff > 0
            and self.precision_bits >= 64
            and self.spectral_gap_lower > 0.0
            and len(self.generator_coefficient_blocks) == 5
            and (
                self.lambda0_interval_newton_enclosed
                or self.base_generator_interval_certified
            )
            and self.base_mass_enclosed
            and self.susceptibility_positive
            and self.mass_susceptibility_ball.is_finite()
            and math.isfinite(self.mass_susceptibility_lower)
            and 0.0 < self.mass_susceptibility_lower
            <= float(self.mass_susceptibility_ball.lower())
            and all(self.mass_residuals_enclosed)
            and self.direction_matrix_interval_certified
            and self.fixed_mass_matrix_direction_jet_enclosed
            and self.normalized_second_derivative_ball.is_finite()
            and self.normalized_third_derivative_ball.is_finite()
            and self.normalized_fourth_derivative_ball.is_finite()
            and self.infinite_length_sum_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_fixed_mass_matrix_direction_jet_closed"
        )


def evaluate_chapter6_arb_fixed_mass_matrix_direction_jet(
    *,
    generator: object,
    direction_matrix_ball: object,
    lambda_effective: float,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    exact_infinite_length: bool = True,
    infinite_geometric_split_length: int = 0,
) -> Chapter6ArbFixedMassMatrixDirectionJet:
    """Enclose a fixed-mass fourth jet for an interval matrix direction."""

    if (
        isinstance(length_cutoff, bool)
        or not isinstance(length_cutoff, int)
        or length_cutoff <= 0
    ):
        raise ValueError("length_cutoff must be a positive integer")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be boolean")
    if not exact_infinite_length:
        raise ValueError("matrix direction jets require exact infinite length")
    if (
        isinstance(infinite_geometric_split_length, bool)
        or not isinstance(infinite_geometric_split_length, int)
        or infinite_geometric_split_length < 0
    ):
        raise ValueError(
            "infinite_geometric_split_length must be a nonnegative integer"
        )
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    target = _positive_real(
        target_molecular_density,
        "target_molecular_density",
    )
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    lambda_center = float(lambda_effective)
    if not math.isfinite(lambda_center):
        raise ValueError("lambda_effective must be finite")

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

    arb, arb_mat, ctx = _load_flint()
    if not isinstance(direction_matrix_ball, arb_mat):
        raise TypeError("direction_matrix_ball must be an Arb matrix")
    dimension = generator_values.shape[0]
    if (
        direction_matrix_ball.nrows() != dimension
        or direction_matrix_ball.ncols() != dimension
    ):
        raise ValueError("direction_matrix_ball must match the generator")
    if any(
        not direction_matrix_ball[row, column].is_finite()
        for row in range(dimension)
        for column in range(dimension)
    ):
        raise ValueError("direction_matrix_ball must be finite")

    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        direction_ball = arb_mat(dimension, dimension)
        for row in range(dimension):
            for column in range(row, dimension):
                value = direction_matrix_ball[row, column].union(
                    direction_matrix_ball[column, row]
                )
                direction_ball[row, column] = value
                direction_ball[column, row] = value
        direction_certified = bool(
            all(
                direction_ball[row, column].contains(
                    direction_matrix_ball[row, column]
                )
                for row in range(dimension)
                for column in range(dimension)
            )
        )

        generator_ball = _arb_matrix_from_binary64(generator_values, arb_mat)
        activity_ball = chapter6_enclose_binary64(activity)
        target_ball = chapter6_enclose_binary64(target)
        lambda_center_ball = chapter6_enclose_binary64(lambda_center)
        lambda_domain = lambda_center_ball + arb(
            0,
            repr(CHAPTER6_ARB_LAMBDA0_NEWTON_RADIUS),
        )
        domain_gap = _spectral_gap_over_lambda_ball(
            gap,
            lambda_center,
            lambda_domain,
        )
        domain_blocks = _generator_coefficient_blocks(
            generator_ball,
            direction_ball,
            (lambda_domain,),
            0,
            arb_mat,
        )
        domain_mass, domain_tail = _mass_from_generator_blocks_with_tail(
            domain_blocks,
            activity_ball,
            domain_gap,
            length_cutoff,
            precision_bits,
            arb,
            True,
            infinite_geometric_split_length,
        )
        susceptibility = (
            domain_mass.susceptibility_ball
            + _positive_tail_interval(
                domain_tail.susceptibility_tail_bound,
                arb,
            )
        )
        if float(susceptibility.lower()) <= 0.0:
            raise RuntimeError("mass susceptibility interval contains zero")

        center_blocks = _generator_coefficient_blocks(
            generator_ball,
            direction_ball,
            (lambda_center_ball,),
            0,
            arb_mat,
        )
        center_mass, _ = _mass_from_generator_blocks_with_tail(
            center_blocks,
            activity_ball,
            domain_gap,
            length_cutoff,
            precision_bits,
            arb,
            True,
            infinite_geometric_split_length,
        )
        center_residual = (
            center_mass.mass_coefficient_balls[0]
            + _positive_tail_interval(
                domain_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )
        lambda_newton = (
            lambda_center_ball + center_residual / susceptibility
        )
        newton_enclosed = _strictly_inside(lambda_newton, lambda_domain)
        if not newton_enclosed:
            raise RuntimeError("lambda0 interval Newton image left its domain")

        base_gap = _spectral_gap_over_lambda_ball(
            gap,
            lambda_center,
            lambda_newton,
        )
        base_blocks = _generator_coefficient_blocks(
            generator_ball,
            direction_ball,
            (lambda_newton,),
            0,
            arb_mat,
        )
        base_mass, base_tail = _mass_from_generator_blocks_with_tail(
            base_blocks,
            activity_ball,
            base_gap,
            length_cutoff,
            precision_bits,
            arb,
            True,
            infinite_geometric_split_length,
        )
        susceptibility = (
            base_mass.susceptibility_ball
            + _positive_tail_interval(
                base_tail.susceptibility_tail_bound,
                arb,
            )
        )
        base_residual = (
            base_mass.mass_coefficient_balls[0]
            + _positive_tail_interval(
                base_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )

        multiplier_coefficients = [lambda_newton]
        substituted_residuals = []
        residual_gates = []
        final_mass = base_mass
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
                generator_ball,
                direction_ball,
                trial_coefficients,
                order,
                arb_mat,
            )
            trial_mass, trial_tail = _mass_from_generator_blocks_with_tail(
                trial_blocks,
                activity_ball,
                base_gap,
                length_cutoff,
                precision_bits,
                arb,
                True,
                infinite_geometric_split_length,
            )
            known = (
                trial_mass.mass_coefficient_balls[order]
                + _symmetric_tail_interval(
                    trial_tail.mass_coefficient_tail_bounds[order],
                    arb,
                )
            )
            multiplier_coefficients.append(known / susceptibility)

            final_blocks = _generator_coefficient_blocks(
                generator_ball,
                direction_ball,
                tuple(multiplier_coefficients),
                order,
                arb_mat,
            )
            final_mass, final_tail = _mass_from_generator_blocks_with_tail(
                final_blocks,
                activity_ball,
                base_gap,
                length_cutoff,
                precision_bits,
                arb,
                True,
                infinite_geometric_split_length,
            )
            residual = (
                final_mass.mass_coefficient_balls[order]
                + _symmetric_tail_interval(
                    final_tail.mass_coefficient_tail_bounds[order],
                    arb,
                )
            )
            substituted_residuals.append(residual)
            residual_gates.append(bool(residual.contains(0)))

        normalized_responses = []
        for order in range(2, 5):
            aggregate = (
                final_mass.aggregate_coefficient_balls[order]
                + _symmetric_tail_interval(
                    final_tail.aggregate_coefficient_tail_bounds[order],
                    arb,
                )
            )
            transformed = (
                aggregate + target_ball * multiplier_coefficients[order]
            )
            normalized_responses.append(
                math.factorial(order) * transformed / target_ball
            )
        normalized_second, normalized_third, normalized_fourth = (
            normalized_responses
        )
        base_enclosed = bool(base_residual.contains(0))
        susceptibility_positive = bool(float(susceptibility.lower()) > 0.0)
        enclosed = bool(
            direction_certified
            and newton_enclosed
            and base_enclosed
            and susceptibility_positive
            and all(residual_gates)
            and normalized_second.is_finite()
            and normalized_third.is_finite()
            and normalized_fourth.is_finite()
        )
        multiplier_derivatives = tuple(
            math.factorial(order) * coefficient
            for order, coefficient in enumerate(multiplier_coefficients)
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbFixedMassMatrixDirectionJet(
        length_cutoff=length_cutoff,
        precision_bits=precision_bits,
        spectral_gap_lower=final_tail.spectral_gap_lower,
        generator_coefficient_blocks=tuple(final_blocks),
        multiplier_coefficient_balls=tuple(multiplier_coefficients),
        multiplier_derivative_balls=multiplier_derivatives,
        substituted_mass_residual_balls=tuple(substituted_residuals),
        normalized_second_derivative_ball=normalized_second,
        normalized_third_derivative_ball=normalized_third,
        normalized_fourth_derivative_ball=normalized_fourth,
        mass_susceptibility_ball=susceptibility,
        mass_susceptibility_lower=math.nextafter(
            float(susceptibility.lower()),
            0.0,
        ),
        lambda0_interval_newton_enclosed=newton_enclosed,
        base_generator_interval_certified=False,
        base_mass_enclosed=base_enclosed,
        susceptibility_positive=susceptibility_positive,
        mass_residuals_enclosed=tuple(residual_gates),
        direction_matrix_interval_certified=direction_certified,
        fixed_mass_matrix_direction_jet_enclosed=enclosed,
        infinite_length_sum_certified=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_fixed_mass_matrix_direction_jet_closed"
            if enclosed
            else "chapter6_arb_fixed_mass_matrix_direction_jet_open"
        ),
    )


def evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base(
    *,
    base_generator_ball: object,
    direction_matrix_ball: object,
    activity_ball: object,
    target_molecular_density_ball: object,
    spectral_gap_lower: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    infinite_geometric_split_length: int = 0,
) -> Chapter6ArbFixedMassMatrixDirectionJet:
    """Continue a fixed-mass direction jet from an enclosed base generator."""

    if (
        isinstance(length_cutoff, bool)
        or not isinstance(length_cutoff, int)
        or length_cutoff <= 0
    ):
        raise ValueError("length_cutoff must be a positive integer")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    if (
        isinstance(infinite_geometric_split_length, bool)
        or not isinstance(infinite_geometric_split_length, int)
        or infinite_geometric_split_length < 0
    ):
        raise ValueError(
            "infinite_geometric_split_length must be a nonnegative integer"
        )
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    arb, arb_mat, ctx = _load_flint()
    for value, name in (
        (base_generator_ball, "base_generator_ball"),
        (direction_matrix_ball, "direction_matrix_ball"),
    ):
        if not isinstance(value, arb_mat):
            raise TypeError(f"{name} must be an Arb matrix")
    dimension = base_generator_ball.nrows()
    if (
        dimension <= 0
        or base_generator_ball.ncols() != dimension
        or direction_matrix_ball.nrows() != dimension
        or direction_matrix_ball.ncols() != dimension
    ):
        raise ValueError("base and direction matrices must be matching square")
    for value, name in (
        (activity_ball, "activity_ball"),
        (target_molecular_density_ball, "target_molecular_density_ball"),
    ):
        if (
            not isinstance(value, arb)
            or not value.is_finite()
            or float(value.lower()) <= 0.0
        ):
            raise ValueError(f"{name} must be a finite positive Arb scalar")

    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        base = arb_mat(dimension, dimension)
        direction = arb_mat(dimension, dimension)
        for row in range(dimension):
            for column in range(row, dimension):
                base_value = base_generator_ball[row, column].union(
                    base_generator_ball[column, row]
                )
                direction_value = direction_matrix_ball[row, column].union(
                    direction_matrix_ball[column, row]
                )
                base[row, column] = base_value
                base[column, row] = base_value
                direction[row, column] = direction_value
                direction[column, row] = direction_value
        base_certified = bool(
            all(
                base[row, column].contains(
                    base_generator_ball[row, column]
                )
                and direction[row, column].contains(
                    direction_matrix_ball[row, column]
                )
                for row in range(dimension)
                for column in range(dimension)
            )
        )

        base_mass, base_tail = _mass_from_generator_blocks_with_tail(
            (base,),
            activity_ball,
            gap,
            length_cutoff,
            precision_bits,
            arb,
            True,
            infinite_geometric_split_length,
        )
        susceptibility = (
            base_mass.susceptibility_ball
            + _positive_tail_interval(
                base_tail.susceptibility_tail_bound,
                arb,
            )
        )
        if float(susceptibility.lower()) <= 0.0:
            raise RuntimeError("mass susceptibility interval contains zero")
        base_residual = (
            base_mass.mass_coefficient_balls[0]
            + _positive_tail_interval(
                base_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_molecular_density_ball
        )

        multiplier_coefficients = [arb(0)]
        substituted_residuals = []
        residual_gates = []
        final_mass = base_mass
        final_tail = base_tail
        final_blocks = (base,)
        for order in range(1, 5):
            trial_coefficients = tuple(
                [
                    *multiplier_coefficients,
                    *[arb(0)]
                    * (order + 1 - len(multiplier_coefficients)),
                ]
            )
            trial_blocks = _generator_coefficient_blocks(
                base,
                direction,
                trial_coefficients,
                order,
                arb_mat,
            )
            trial_mass, trial_tail = _mass_from_generator_blocks_with_tail(
                trial_blocks,
                activity_ball,
                gap,
                length_cutoff,
                precision_bits,
                arb,
                True,
                infinite_geometric_split_length,
            )
            known = (
                trial_mass.mass_coefficient_balls[order]
                + _symmetric_tail_interval(
                    trial_tail.mass_coefficient_tail_bounds[order],
                    arb,
                )
            )
            multiplier_coefficients.append(known / susceptibility)

            final_blocks = _generator_coefficient_blocks(
                base,
                direction,
                tuple(multiplier_coefficients),
                order,
                arb_mat,
            )
            final_mass, final_tail = _mass_from_generator_blocks_with_tail(
                final_blocks,
                activity_ball,
                gap,
                length_cutoff,
                precision_bits,
                arb,
                True,
                infinite_geometric_split_length,
            )
            residual = (
                final_mass.mass_coefficient_balls[order]
                + _symmetric_tail_interval(
                    final_tail.mass_coefficient_tail_bounds[order],
                    arb,
                )
            )
            substituted_residuals.append(residual)
            residual_gates.append(bool(residual.contains(0)))

        normalized_responses = []
        for order in range(2, 5):
            aggregate = (
                final_mass.aggregate_coefficient_balls[order]
                + _symmetric_tail_interval(
                    final_tail.aggregate_coefficient_tail_bounds[order],
                    arb,
                )
            )
            transformed = (
                aggregate
                + target_molecular_density_ball
                * multiplier_coefficients[order]
            )
            normalized_responses.append(
                math.factorial(order)
                * transformed
                / target_molecular_density_ball
            )
        normalized_second, normalized_third, normalized_fourth = (
            normalized_responses
        )
        base_enclosed = bool(base_residual.contains(0))
        susceptibility_positive = bool(float(susceptibility.lower()) > 0.0)
        enclosed = bool(
            base_certified
            and base_enclosed
            and susceptibility_positive
            and all(residual_gates)
            and normalized_second.is_finite()
            and normalized_third.is_finite()
            and normalized_fourth.is_finite()
        )
        multiplier_derivatives = tuple(
            math.factorial(order) * coefficient
            for order, coefficient in enumerate(multiplier_coefficients)
        )
    finally:
        ctx.prec = previous

    return Chapter6ArbFixedMassMatrixDirectionJet(
        length_cutoff=length_cutoff,
        precision_bits=precision_bits,
        spectral_gap_lower=final_tail.spectral_gap_lower,
        generator_coefficient_blocks=tuple(final_blocks),
        multiplier_coefficient_balls=tuple(multiplier_coefficients),
        multiplier_derivative_balls=multiplier_derivatives,
        substituted_mass_residual_balls=tuple(substituted_residuals),
        normalized_second_derivative_ball=normalized_second,
        normalized_third_derivative_ball=normalized_third,
        normalized_fourth_derivative_ball=normalized_fourth,
        mass_susceptibility_ball=susceptibility,
        mass_susceptibility_lower=math.nextafter(
            float(susceptibility.lower()),
            0.0,
        ),
        lambda0_interval_newton_enclosed=False,
        base_generator_interval_certified=base_certified,
        base_mass_enclosed=base_enclosed,
        susceptibility_positive=susceptibility_positive,
        mass_residuals_enclosed=tuple(residual_gates),
        direction_matrix_interval_certified=base_certified,
        fixed_mass_matrix_direction_jet_enclosed=enclosed,
        infinite_length_sum_certified=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_fixed_mass_matrix_direction_jet_closed"
            if enclosed
            else "chapter6_arb_fixed_mass_matrix_direction_jet_open"
        ),
    )

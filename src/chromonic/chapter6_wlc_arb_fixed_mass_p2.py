"""Arb fixed-mass P2 jet components for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    _validated_arb_coefficient_blocks,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet_balls,
)


CHAPTER6_ARB_SYMMETRY_RELATIVE_TOLERANCE = 1e-12
CHAPTER6_ARB_LAMBDA0_NEWTON_RADIUS = 1e-10


@dataclass(frozen=True)
class Chapter6ArbFiniteLengthMassJet:
    """Finite-length molecular-mass coefficients from a unit-step jet."""

    order: int
    block_size: int
    maximum_length: int
    aggregate_coefficient_balls: tuple[Any, ...]
    mass_coefficient_balls: tuple[Any, ...]
    susceptibility_ball: Any
    maximum_mass_radius: float
    recurrence_closed: bool
    base_partitions_positive: bool
    susceptibility_positive: bool
    p2_fixed_mass_multiplier_jet_enclosed: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.recurrence_closed
            and self.base_partitions_positive
            and self.susceptibility_positive
            and not self.p2_fixed_mass_multiplier_jet_enclosed
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_finite_length_mass_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbInfiniteLengthMassJet:
    """Exact finite-modal sum over every annealed chain length."""

    order: int
    block_size: int
    spectral_gap_lower: float
    spectral_radius_upper_bound: float
    geometric_split_length: int
    aggregate_coefficient_balls: tuple[Any, ...]
    mass_coefficient_balls: tuple[Any, ...]
    susceptibility_ball: Any
    maximum_mass_radius: float
    resolvent_entries_finite: bool
    susceptibility_positive: bool
    infinite_length_sum_certified: bool
    fixed_mass_multiplier_jet_enclosed: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.resolvent_entries_finite
            and self.susceptibility_positive
            and self.infinite_length_sum_certified
            and not self.fixed_mass_multiplier_jet_enclosed
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_infinite_length_mass_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbMassJetTail:
    """Positive upper bounds for every omitted mass-jet coefficient."""

    order: int
    length_cutoff: int
    spectral_gap_lower: float
    geometric_ratio_ball: Any
    generator_coefficient_norm_bounds: tuple[Any, ...]
    geometric_moment_balls: tuple[Any, ...]
    aggregate_coefficient_tail_bounds: tuple[Any, ...]
    mass_coefficient_tail_bounds: tuple[Any, ...]
    susceptibility_tail_bound: Any
    maximum_tail_upper_bound: float
    geometric_tail_closed: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.geometric_tail_closed
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_mass_jet_tail_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbFixedMassDirectionJet:
    """Validated fixed-mass jet along one normalized interaction direction."""

    order: int
    direction_coordinates: tuple[float, ...]
    length_cutoff: int
    precision_bits: int
    spectral_gap_lower: float
    infinite_geometric_split_length: int
    lambda0_domain_ball: Any
    lambda0_newton_image_ball: Any
    target_molecular_density_ball: Any
    multiplier_coefficient_balls: tuple[Any, ...]
    multiplier_derivative_balls: tuple[Any, ...]
    finite_aggregate_coefficient_balls: tuple[Any, ...]
    aggregate_coefficient_tail_bounds: tuple[Any, ...]
    finite_mass_coefficient_balls: tuple[Any, ...]
    mass_coefficient_tail_bounds: tuple[Any, ...]
    base_mass_residual_ball: Any
    substituted_mass_residual_balls: tuple[Any, ...]
    all_length_susceptibility_ball: Any
    normalized_second_derivative_ball: Any
<<<<<<< HEAD
    normalized_third_derivative_ball: Any | None
    normalized_fourth_derivative_ball: Any | None
=======
    normalized_third_derivative_ball: Any
    normalized_fourth_derivative_ball: Any
>>>>>>> ae8ba15b6700e5a5aa81977278bab0f09a3fba67
    mass_residuals_enclosed: tuple[bool, ...]
    maximum_multiplier_radius: float
    maximum_mass_residual_radius: float
    lambda0_interval_newton_enclosed: bool
    base_mass_enclosed: bool
    susceptibility_positive: bool
    fixed_mass_direction_jet_enclosed: bool
    infinite_length_sum_certified: bool
    length_cutoff_removed: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_direction_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.order in (2, 3, 4)
            and self.lambda0_interval_newton_enclosed
            and self.base_mass_enclosed
            and self.susceptibility_positive
            and all(self.mass_residuals_enclosed)
            and self.fixed_mass_direction_jet_enclosed
            and self.infinite_length_sum_certified == self.length_cutoff_removed
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_direction_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_fixed_mass_direction_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbFixedMassP2Jet:
    """Validated fixed-mass multiplier jet along the whitened P2 path."""

    length_cutoff: int
    precision_bits: int
    spectral_gap_lower: float
    lambda0_domain_ball: Any
    lambda0_newton_image_ball: Any
    target_molecular_density_ball: Any
    multiplier_coefficient_balls: tuple[Any, ...]
    multiplier_derivative_balls: tuple[Any, ...]
    finite_aggregate_coefficient_balls: tuple[Any, ...]
    aggregate_coefficient_tail_bounds: tuple[Any, ...]
    finite_mass_coefficient_balls: tuple[Any, ...]
    mass_coefficient_tail_bounds: tuple[Any, ...]
    base_mass_residual_ball: Any
    substituted_mass_residual_balls: tuple[Any, ...]
    all_length_susceptibility_ball: Any
    mass_residuals_enclosed: tuple[bool, ...]
    maximum_multiplier_radius: float
    maximum_mass_residual_radius: float
    lambda0_interval_newton_enclosed: bool
    base_mass_enclosed: bool
    susceptibility_positive: bool
    p2_fixed_mass_multiplier_jet_enclosed: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.lambda0_interval_newton_enclosed
            and self.base_mass_enclosed
            and self.susceptibility_positive
            and all(self.mass_residuals_enclosed)
            and self.p2_fixed_mass_multiplier_jet_enclosed
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_fixed_mass_p2_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbP2CenterFourthResponse:
    """Enclosed center fourth response along the whitened P2 direction."""

    transformed_potential_coefficient_ball: Any
    normalized_fourth_derivative_ball: Any
    diagonal_fourth_derivative_upper_bound: float
    polarization_constant: float
    multilinear_fourth_derivative_upper_bound: float
    working_energy_radius: float
    p2_tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    p2_center_fourth_response_enclosed: bool
    p2_outward_budget_positive: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.p2_center_fourth_response_enclosed
            and self.p2_outward_budget_positive
            and not self.finite_length_interval_certified
            and not self.finite_angular_interval_certified
            and not self.finite_low_tensor_certified
            and not self.finite_low_block_certified
            and not self.low_projection_certified
            and not self.source_specific_p2_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_p2_center_fourth_response_closed"
        )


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


def _outward_float_upper(value: Any) -> float:
    midpoint, radius, exponent = value.mid_rad_10exp()
    exponent = int(exponent)
    decimal_upper = int(midpoint) + int(radius)
    if exponent >= 0:
        exact_upper = Fraction(decimal_upper * 10**exponent)
    else:
        exact_upper = Fraction(decimal_upper, 10 ** (-exponent))
    upper = float(exact_upper)
    if Fraction.from_float(upper) < exact_upper:
        upper = math.nextafter(upper, math.inf)
    if not math.isfinite(upper) or upper < 0.0:
        raise ValueError("Arb upper bound must be finite and nonnegative")
    return math.nextafter(upper, math.inf)


def _outward_positive_product(*values: float) -> float:
    result = 1.0
    for value in values:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("outward product factors must be finite and positive")
        result = math.nextafter(result * value, math.inf)
    return result


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _arb_geometric_moment_tail(
    ratio: Any,
    first_length: int,
    order: int,
    arb: Any,
) -> Any:
    if order < 0 or order > 5:
        raise ValueError("geometric moment order must be between zero and five")
    one_minus = 1 - ratio
    shifted_moments = (
        1 / one_minus,
        ratio / one_minus**2,
        ratio * (1 + ratio) / one_minus**3,
        ratio * (1 + 4 * ratio + ratio**2) / one_minus**4,
        ratio * (1 + 11 * ratio + 11 * ratio**2 + ratio**3) / one_minus**5,
        ratio
        * (1 + 26 * ratio + 66 * ratio**2 + 26 * ratio**3 + ratio**4)
        / one_minus**6,
    )
    shifted = arb(0)
    for index in range(order + 1):
        shifted += (
            math.comb(order, index)
            * first_length ** (order - index)
            * shifted_moments[index]
        )
    return ratio**first_length * shifted


def evaluate_chapter6_arb_mass_jet_tail(
    activity_ball: object,
    spectral_gap_lower: float,
    generator_coefficient_norm_bounds: object,
    length_cutoff: int,
) -> Chapter6ArbMassJetTail:
    """Bound all omitted molecular-mass jet coefficients through order four."""

    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    arb, _, _ = _load_flint()
    if not isinstance(activity_ball, arb):
        raise TypeError("activity_ball must be an Arb scalar")
    if not activity_ball.is_finite() or float(activity_ball.lower()) <= 0.0:
        raise ValueError("activity_ball must be finite and positive")
    if isinstance(generator_coefficient_norm_bounds, (str, bytes)):
        raise TypeError("generator coefficient norms must be Arb scalars")
    try:
        norms = tuple(generator_coefficient_norm_bounds)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("generator coefficient norms must be Arb scalars") from error
    if len(norms) > 4:
        raise ValueError("at most four generator norms are supported")
    if not all(isinstance(value, arb) for value in norms):
        raise TypeError("generator coefficient norms must be Arb scalars")
    if any(not value.is_finite() or float(value.lower()) < 0.0 for value in norms):
        raise ValueError("generator coefficient norms must be nonnegative")

    conservative_gap = math.nextafter(gap, -math.inf)
    ratio = arb(repr(-conservative_gap)).exp()
    if float(ratio.lower()) <= 0.0 or float(ratio.upper()) >= 1.0:
        raise ValueError("spectral gap must produce a ratio between zero and one")
    first = cutoff + 1
    moments = tuple(
        _arb_geometric_moment_tail(ratio, first, order, arb) for order in range(0, 6)
    )
    b1 = norms[0] if len(norms) >= 1 else arb(0)
    b2 = norms[1] if len(norms) >= 2 else arb(0)
    b3 = norms[2] if len(norms) >= 3 else arb(0)
    b4 = norms[3] if len(norms) >= 4 else arb(0)
    s0, s1, s2, s3, s4, s5 = moments
    aggregate_bounds = (
        activity_ball * s0,
        activity_ball * b1 * s1,
        activity_ball * (b2 * s1 + b1**2 * s2 / 2),
        activity_ball * (b3 * s1 + b1 * b2 * s2 + b1**3 * s3 / 6),
        activity_ball
        * (
            b4 * s1 + (b1 * b3 + b2**2 / 2) * s2 + b1**2 * b2 * s3 / 2 + b1**4 * s4 / 24
        ),
    )[: len(norms) + 1]
    mass_bounds = (
        activity_ball * s1,
        activity_ball * b1 * s2,
        activity_ball * (b2 * s2 + b1**2 * s3 / 2),
        activity_ball * (b3 * s2 + b1 * b2 * s3 + b1**3 * s4 / 6),
        activity_ball
        * (
            b4 * s2 + (b1 * b3 + b2**2 / 2) * s3 + b1**2 * b2 * s4 / 2 + b1**4 * s5 / 24
        ),
    )[: len(norms) + 1]
    susceptibility = activity_ball * s2
    diagnostics = (
        *moments,
        *aggregate_bounds,
        *mass_bounds,
        susceptibility,
    )
    closed = bool(
        all(value.is_finite() and float(value.lower()) >= 0.0 for value in diagnostics)
    )
    maximum_tail = max(
        _outward_float_upper(value)
        for value in (*aggregate_bounds, *mass_bounds, susceptibility)
    )
    return Chapter6ArbMassJetTail(
        order=len(norms),
        length_cutoff=cutoff,
        spectral_gap_lower=conservative_gap,
        geometric_ratio_ball=ratio,
        generator_coefficient_norm_bounds=norms,
        geometric_moment_balls=moments,
        aggregate_coefficient_tail_bounds=aggregate_bounds,
        mass_coefficient_tail_bounds=mass_bounds,
        susceptibility_tail_bound=susceptibility,
        maximum_tail_upper_bound=maximum_tail,
        geometric_tail_closed=closed,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_mass_jet_tail_closed"
            if closed
            else "chapter6_arb_mass_jet_tail_not_closed"
        ),
    )


def _arb_matrix_from_binary64(
    values: np.ndarray,
    arb_mat: Any,
    absolute_error_bounds: np.ndarray | None = None,
) -> Any:
    rows, columns = values.shape
    errors = (
        np.zeros_like(values)
        if absolute_error_bounds is None
        else np.asarray(absolute_error_bounds, dtype=float)
    )
    if errors.shape != values.shape:
        raise ValueError("absolute_error_bounds must match the matrix")
    if np.any(~np.isfinite(errors)) or np.any(errors < 0.0):
        raise ValueError("absolute_error_bounds must be finite and nonnegative")
    matrix = arb_mat(rows, columns)
    arb = _load_flint()[0]
    for row in range(rows):
        for column in range(columns):
            matrix[row, column] = chapter6_enclose_binary64(
                float(values[row, column])
            ) + arb(0, repr(float(errors[row, column])))
    return matrix


def _lower_triangle_symmetric_projection(
    values: np.ndarray,
    name: str,
) -> np.ndarray:
    projected = np.tril(values) + np.tril(values, k=-1).T
    defect = float(np.max(np.abs(values - projected)))
    scale = max(1.0, float(np.max(np.abs(projected))))
    if defect > CHAPTER6_ARB_SYMMETRY_RELATIVE_TOLERANCE * scale:
        raise ValueError(f"{name} must be symmetric")
    return projected


def _spectral_gap_over_lambda_ball(
    reference_gap: float,
    reference_lambda: float,
    lambda_ball: Any,
) -> float:
    downward_shift = max(0.0, reference_lambda - float(lambda_ball.lower()))
    shifted_gap = math.nextafter(reference_gap - downward_shift, -math.inf)
    if shifted_gap <= 0.0:
        raise RuntimeError("lambda0 domain exhausts the certified spectral gap")
    return shifted_gap


def _strictly_inside(inner: Any, outer: Any) -> bool:
    return bool(
        float(outer.lower()) < float(inner.lower())
        and float(inner.upper()) < float(outer.upper())
    )


def _arb_zero_matrix(dimension: int, arb_mat: Any) -> Any:
    return arb_mat(dimension, dimension)


def _subtract_diagonal(matrix: Any, shift: Any, arb_mat: Any) -> Any:
    dimension = matrix.nrows()
    result = arb_mat(dimension, dimension)
    for row in range(dimension):
        for column in range(dimension):
            result[row, column] = matrix[row, column]
        result[row, row] -= shift
    return result


def _positive_tail_interval(upper_bound: Any, arb: Any) -> Any:
    upper = upper_bound.upper()
    return arb(upper / 2, upper / 2)


def _symmetric_tail_interval(upper_bound: Any, arb: Any) -> Any:
    return arb(0, upper_bound.upper())


def _arb_row_sum_norm_bound(matrix: Any, arb: Any) -> Any:
    row_sums = []
    for row in range(matrix.nrows()):
        total = arb(0)
        for column in range(matrix.ncols()):
            total += abs(matrix[row, column])
        row_sums.append(total)
    largest_upper = row_sums[0].upper()
    for total in row_sums[1:]:
        largest_upper = largest_upper.max(total.upper())
    return arb(largest_upper.upper())


def evaluate_chapter6_arb_p2_direction_norm_upper(
    p2_gaunt_matrix: object,
    interaction_weight: float,
    precision_bits: int = 128,
) -> float:
    """Return an outward spectral-norm upper bound for ``-sqrt(w2) G2``."""

    weight = _positive_real(interaction_weight, "interaction_weight")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    gaunt_values = np.asarray(p2_gaunt_matrix, dtype=float)
    if (
        gaunt_values.ndim != 2
        or gaunt_values.shape[0] != gaunt_values.shape[1]
        or np.any(~np.isfinite(gaunt_values))
    ):
        raise ValueError("P2 Gaunt matrix must be finite and square")
    gaunt_values = _lower_triangle_symmetric_projection(
        gaunt_values,
        "P2 Gaunt matrix",
    )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        gaunt_ball = _arb_matrix_from_binary64(gaunt_values, arb_mat)
        direction = gaunt_ball * (-chapter6_enclose_binary64(weight).sqrt())
        row_norm = _arb_row_sum_norm_bound(direction, arb)
        return _outward_float_upper(row_norm)
    finally:
        ctx.prec = previous


def _generator_coefficient_blocks(
    generator_ball: Any,
    p2_direction_ball: Any,
    multiplier_coefficients: tuple[Any, ...],
    order: int,
    arb_mat: Any,
) -> tuple[Any, ...]:
    blocks = [
        _subtract_diagonal(
            generator_ball,
            multiplier_coefficients[0],
            arb_mat,
        )
    ]
    if order >= 1:
        blocks.append(
            _subtract_diagonal(
                p2_direction_ball,
                multiplier_coefficients[1],
                arb_mat,
            )
        )
    for coefficient_order in range(2, order + 1):
        blocks.append(
            _subtract_diagonal(
                _arb_zero_matrix(generator_ball.nrows(), arb_mat),
                multiplier_coefficients[coefficient_order],
                arb_mat,
            )
        )
    return tuple(blocks)


def _finite_mass_from_generator_blocks(
    blocks: tuple[Any, ...],
    activity_ball: Any,
    length_cutoff: int,
    precision_bits: int,
    arb: Any,
) -> Chapter6ArbFiniteLengthMassJet:
    unit = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        blocks,
        contour_length_ball=arb(1),
        precision_bits=precision_bits,
    )
    return evaluate_chapter6_arb_finite_length_mass_jet_binary(
        unit.coefficient_blocks,
        activity_ball=activity_ball,
        maximum_length=length_cutoff,
        base_transfer_positive_definite=True,
    )


def _zero_mass_jet_tail(
    order: int,
    spectral_gap_lower: float,
    length_cutoff: int,
    arb: Any,
) -> Chapter6ArbMassJetTail:
    zero = arb(0)
    ratio = arb(repr(-spectral_gap_lower)).exp()
    return Chapter6ArbMassJetTail(
        order=order,
        length_cutoff=length_cutoff,
        spectral_gap_lower=spectral_gap_lower,
        geometric_ratio_ball=ratio,
        generator_coefficient_norm_bounds=tuple(zero for _ in range(order)),
        geometric_moment_balls=tuple(zero for _ in range(6)),
        aggregate_coefficient_tail_bounds=tuple(zero for _ in range(order + 1)),
        mass_coefficient_tail_bounds=tuple(zero for _ in range(order + 1)),
        susceptibility_tail_bound=zero,
        maximum_tail_upper_bound=0.0,
        geometric_tail_closed=True,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_arb_mass_jet_tail_closed",
    )


def _mass_from_generator_blocks_with_tail(
    blocks: tuple[Any, ...],
    activity_ball: Any,
    spectral_gap_lower: float,
    length_cutoff: int,
    precision_bits: int,
    arb: Any,
    exact_infinite_length: bool,
    infinite_geometric_split_length: int,
) -> tuple[
    Chapter6ArbFiniteLengthMassJet | Chapter6ArbInfiniteLengthMassJet,
    Chapter6ArbMassJetTail,
]:
    if exact_infinite_length:
        unit = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            blocks,
            contour_length_ball=arb(1),
            precision_bits=precision_bits,
        )
        mass = evaluate_chapter6_arb_infinite_length_mass_jet(
            unit.coefficient_blocks,
            activity_ball=activity_ball,
            spectral_gap_lower=spectral_gap_lower,
            geometric_split_length=infinite_geometric_split_length,
        )
        return mass, _zero_mass_jet_tail(
            len(blocks) - 1,
            spectral_gap_lower,
            length_cutoff,
            arb,
        )
    mass = _finite_mass_from_generator_blocks(
        blocks,
        activity_ball,
        length_cutoff,
        precision_bits,
        arb,
    )
    norms = tuple(_arb_row_sum_norm_bound(block, arb) for block in blocks[1:])
    tail = evaluate_chapter6_arb_mass_jet_tail(
        activity_ball=activity_ball,
        spectral_gap_lower=spectral_gap_lower,
        generator_coefficient_norm_bounds=norms,
        length_cutoff=length_cutoff,
    )
    return mass, tail


def evaluate_chapter6_arb_fixed_mass_direction_jet(
    generator: object,
    gaunt_matrices: object,
    interaction_weights: object,
    direction_coordinates: object,
    lambda_effective: float,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
    normalize_direction_coordinates: bool = False,
    exact_infinite_length: bool = False,
    infinite_geometric_split_length: int = 0,
    maximum_order: int = 4,
    generator_absolute_error_bounds: object | None = None,
    target_molecular_density_radius: float = 0.0,
) -> Chapter6ArbFixedMassDirectionJet:
    """Enclose the fixed-mass jet along a normalized low-mode direction."""

    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    if (
        isinstance(maximum_order, bool)
        or not isinstance(maximum_order, Integral)
        or int(maximum_order) not in (2, 3, 4)
    ):
        raise ValueError("maximum_order must be two, three, or four")
    jet_order = int(maximum_order)
    lambda_center = float(lambda_effective)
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
    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    generator_values = np.asarray(generator, dtype=float)
    try:
        gaunt_sequence = tuple(gaunt_matrices)
        weight_sequence = tuple(interaction_weights)
        coordinate_sequence = tuple(direction_coordinates)
    except TypeError as error:
        raise TypeError(
            "gaunt_matrices, interaction_weights, and direction_coordinates "
            "must be finite sequences"
        ) from error
    if not (
        len(gaunt_sequence) == len(weight_sequence) == len(coordinate_sequence) > 0
    ):
        raise ValueError(
            "gaunt_matrices, interaction_weights, and direction_coordinates "
            "must have the same nonzero length"
        )
    weights = tuple(
        _positive_real(value, f"interaction_weights[{index}]")
        for index, value in enumerate(weight_sequence)
    )
    if not isinstance(normalize_direction_coordinates, bool):
        raise TypeError("normalize_direction_coordinates must be a boolean")
    if not isinstance(exact_infinite_length, bool):
        raise TypeError("exact_infinite_length must be a boolean")
    geometric_split = _nonnegative_integer(
        infinite_geometric_split_length,
        "infinite_geometric_split_length",
    )
    if any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in coordinate_sequence
    ):
        raise TypeError("direction_coordinates must be finite real scalars")
    coordinates = tuple(float(value) for value in coordinate_sequence)
    if any(not math.isfinite(value) for value in coordinates):
        raise ValueError("direction_coordinates must be finite")
    coordinate_norm_squared = math.fsum(value * value for value in coordinates)
    if coordinate_norm_squared <= 0.0:
        raise ValueError("direction_coordinates must be nonzero")
    if not normalize_direction_coordinates and not math.isclose(
        coordinate_norm_squared,
        1.0,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("direction_coordinates must have unit Euclidean norm")
    if normalize_direction_coordinates:
        coordinate_norm = math.sqrt(coordinate_norm_squared)
        normalized_coordinates = tuple(value / coordinate_norm for value in coordinates)
    else:
        normalized_coordinates = coordinates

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
    if generator_absolute_error_bounds is None:
        generator_errors = np.zeros_like(generator_values)
    else:
        generator_errors = np.asarray(
            generator_absolute_error_bounds,
            dtype=float,
        )
        if generator_errors.shape != generator_values.shape:
            raise ValueError(
                "generator_absolute_error_bounds must match the generator"
            )
        if np.any(~np.isfinite(generator_errors)) or np.any(
            generator_errors < 0.0
        ):
            raise ValueError(
                "generator_absolute_error_bounds must be finite and "
                "nonnegative"
            )
        if not np.array_equal(generator_errors, generator_errors.T):
            raise ValueError(
                "generator_absolute_error_bounds must be exactly symmetric"
            )
    projected_gaunt_values = []
    for index, gaunt_matrix in enumerate(gaunt_sequence):
        gaunt_values = np.asarray(gaunt_matrix, dtype=float)
        if gaunt_values.shape != generator_values.shape or np.any(
            ~np.isfinite(gaunt_values)
        ):
            raise ValueError("every Gaunt matrix must match the finite generator")
        projected_gaunt_values.append(
            _lower_triangle_symmetric_projection(
                gaunt_values,
                f"gaunt_matrices[{index}]",
            )
        )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        generator_ball = _arb_matrix_from_binary64(
            generator_values,
            arb_mat,
            generator_errors,
        )
        direction_ball = _arb_zero_matrix(generator_values.shape[0], arb_mat)
        raw_coordinate_balls = tuple(
            (
                arb(int(value))
                if isinstance(value, Integral) and not isinstance(value, bool)
                else chapter6_enclose_binary64(float(value))
            )
            for value in coordinate_sequence
        )
        if normalize_direction_coordinates:
            coordinate_norm_ball = sum(
                (value**2 for value in raw_coordinate_balls),
                arb(0),
            ).sqrt()
            coordinate_balls = tuple(
                value / coordinate_norm_ball for value in raw_coordinate_balls
            )
        else:
            coordinate_balls = raw_coordinate_balls
        for coordinate_ball, weight, gaunt_values in zip(
            coordinate_balls,
            weights,
            projected_gaunt_values,
        ):
            gaunt_ball = _arb_matrix_from_binary64(gaunt_values, arb_mat)
            weight_ball = chapter6_enclose_binary64(weight)
            direction_ball += gaunt_ball * (-coordinate_ball * weight_ball.sqrt())
        activity_ball = chapter6_enclose_binary64(activity)
        target_ball = chapter6_enclose_binary64(target)
        if target_radius > 0.0:
            target_ball += arb(0, repr(target_radius))
        lambda_center_ball = chapter6_enclose_binary64(lambda_center)
        generator_error_norm = math.nextafter(
            max(
                (
                    math.fsum(float(value) for value in row)
                    for row in generator_errors
                ),
                default=0.0,
            ),
            math.inf,
        )
        lambda_domain_radius = math.nextafter(
            CHAPTER6_ARB_LAMBDA0_NEWTON_RADIUS
            + math.nextafter(2.0 * generator_error_norm, math.inf),
            math.inf,
        )
        # The mass susceptibility is the second aggregate-length moment and
        # therefore dominates the molecular density because n**2 >= n for
        # every integer aggregate length n >= 1.  This supplies an explicit
        # interval-Newton domain allowance when the target density itself is
        # an interval.
        if target_radius > 0.0:
            density_multiplier_allowance = math.nextafter(
                target_radius / (target - target_radius),
                math.inf,
            )
            lambda_domain_radius = math.nextafter(
                lambda_domain_radius + density_multiplier_allowance,
                math.inf,
            )
        lambda_domain = lambda_center_ball + arb(
            0,
            repr(lambda_domain_radius),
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
        domain_finite, domain_tail = _mass_from_generator_blocks_with_tail(
            domain_blocks,
            activity_ball,
            domain_gap,
            cutoff,
            precision,
            arb,
            exact_infinite_length,
            geometric_split,
        )
        domain_susceptibility = (
            domain_finite.susceptibility_ball
            + _positive_tail_interval(
                domain_tail.susceptibility_tail_bound,
                arb,
            )
        )
        if float(domain_susceptibility.lower()) <= 0.0:
            raise RuntimeError("mass susceptibility interval contains zero")
        center_blocks = _generator_coefficient_blocks(
            generator_ball,
            direction_ball,
            (lambda_center_ball,),
            0,
            arb_mat,
        )
        center_finite, _ = _mass_from_generator_blocks_with_tail(
            center_blocks,
            activity_ball,
            domain_gap,
            cutoff,
            precision,
            arb,
            exact_infinite_length,
            geometric_split,
        )
        center_residual = (
            center_finite.mass_coefficient_balls[0]
            + _positive_tail_interval(
                domain_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )
        lambda_newton_image = (
            lambda_center_ball + center_residual / domain_susceptibility
        )
        lambda_newton_enclosed = _strictly_inside(
            lambda_newton_image,
            lambda_domain,
        )
        if not lambda_newton_enclosed:
            raise RuntimeError("lambda0 interval Newton image left its domain")
        lambda_zero = lambda_newton_image
        base_gap = _spectral_gap_over_lambda_ball(
            gap,
            lambda_center,
            lambda_zero,
        )
        base_blocks = _generator_coefficient_blocks(
            generator_ball,
            direction_ball,
            (lambda_zero,),
            0,
            arb_mat,
        )
        base_finite, base_tail = _mass_from_generator_blocks_with_tail(
            base_blocks,
            activity_ball,
            base_gap,
            cutoff,
            precision,
            arb,
            exact_infinite_length,
            geometric_split,
        )
        susceptibility = base_finite.susceptibility_ball + _positive_tail_interval(
            base_tail.susceptibility_tail_bound,
            arb,
        )
        base_residual = (
            base_finite.mass_coefficient_balls[0]
            + _positive_tail_interval(
                base_tail.mass_coefficient_tail_bounds[0],
                arb,
            )
            - target_ball
        )

        multiplier_coefficients = [lambda_zero]
        substituted_residuals = []
        residual_gates = []
        final_finite = base_finite
        final_tail = base_tail
        for order in range(1, jet_order + 1):
            trial_coefficients = tuple(
                [
                    *multiplier_coefficients,
                    *[arb(0)] * (order + 1 - len(multiplier_coefficients)),
                ]
            )
            trial_blocks = _generator_coefficient_blocks(
                generator_ball,
                direction_ball,
                trial_coefficients,
                order,
                arb_mat,
            )
            trial_finite, trial_tail = _mass_from_generator_blocks_with_tail(
                trial_blocks,
                activity_ball,
                base_gap,
                cutoff,
                precision,
                arb,
                exact_infinite_length,
                geometric_split,
            )
            known_coefficient = trial_finite.mass_coefficient_balls[
                order
            ] + _symmetric_tail_interval(
                trial_tail.mass_coefficient_tail_bounds[order],
                arb,
            )
            multiplier_coefficients.append(known_coefficient / susceptibility)

            final_blocks = _generator_coefficient_blocks(
                generator_ball,
                direction_ball,
                tuple(multiplier_coefficients),
                order,
                arb_mat,
            )
            final_finite, final_tail = _mass_from_generator_blocks_with_tail(
                final_blocks,
                activity_ball,
                base_gap,
                cutoff,
                precision,
                arb,
                exact_infinite_length,
                geometric_split,
            )
            residual = final_finite.mass_coefficient_balls[
                order
            ] + _symmetric_tail_interval(
                final_tail.mass_coefficient_tail_bounds[order],
                arb,
            )
            substituted_residuals.append(residual)
            residual_gates.append(bool(residual.contains(0)))

        multiplier_derivatives = tuple(
            math.factorial(order) * coefficient
            for order, coefficient in enumerate(multiplier_coefficients)
        )
        base_mass_enclosed = bool(base_residual.contains(0))
        susceptibility_positive = bool(float(susceptibility.lower()) > 0.0)
        aggregate_second = final_finite.aggregate_coefficient_balls[
            2
        ] + _symmetric_tail_interval(
            final_tail.aggregate_coefficient_tail_bounds[2],
            arb,
        )
        transformed_second = aggregate_second + target_ball * multiplier_coefficients[2]
        normalized_second = math.factorial(2) * transformed_second / target_ball
        if jet_order >= 3:
            aggregate_third = final_finite.aggregate_coefficient_balls[
                3
            ] + _symmetric_tail_interval(
                final_tail.aggregate_coefficient_tail_bounds[3],
                arb,
            )
            transformed_third = (
                aggregate_third + target_ball * multiplier_coefficients[3]
            )
            normalized_third = (
                math.factorial(3) * transformed_third / target_ball
            )
        else:
            normalized_third = None
        if jet_order == 4:
            aggregate_fourth = final_finite.aggregate_coefficient_balls[
                4
            ] + _symmetric_tail_interval(
                final_tail.aggregate_coefficient_tail_bounds[4],
                arb,
            )
            transformed_fourth = (
                aggregate_fourth + target_ball * multiplier_coefficients[4]
            )
            normalized_fourth = math.factorial(4) * transformed_fourth / target_ball
        else:
            normalized_fourth = None
        direction_enclosed = bool(
            lambda_newton_enclosed
            and base_mass_enclosed
            and susceptibility_positive
            and all(residual_gates)
<<<<<<< HEAD
            and normalized_second.is_finite()
            and (normalized_third is None or normalized_third.is_finite())
            and (normalized_fourth is None or normalized_fourth.is_finite())
=======
        )
        aggregate_second = (
            final_finite.aggregate_coefficient_balls[2]
            + _symmetric_tail_interval(
                final_tail.aggregate_coefficient_tail_bounds[2],
                arb,
            )
        )
        aggregate_fourth = (
            final_finite.aggregate_coefficient_balls[4]
            + _symmetric_tail_interval(
                final_tail.aggregate_coefficient_tail_bounds[4],
                arb,
            )
        )
        aggregate_third = (
            final_finite.aggregate_coefficient_balls[3]
            + _symmetric_tail_interval(
                final_tail.aggregate_coefficient_tail_bounds[3],
                arb,
            )
        )
        transformed_second = (
            aggregate_second
            + target_ball * multiplier_coefficients[2]
        )
        normalized_second = (
            math.factorial(2) * transformed_second / target_ball
        )
        transformed_third = (
            aggregate_third
            + target_ball * multiplier_coefficients[3]
        )
        normalized_third = (
            math.factorial(3) * transformed_third / target_ball
        )
        transformed_fourth = (
            aggregate_fourth
            + target_ball * multiplier_coefficients[4]
        )
        normalized_fourth = (
            math.factorial(4) * transformed_fourth / target_ball
>>>>>>> ae8ba15b6700e5a5aa81977278bab0f09a3fba67
        )
        direction_enclosed = bool(
            direction_enclosed
            and normalized_second.is_finite()
            and normalized_third.is_finite()
            and normalized_fourth.is_finite()
        )
        maximum_multiplier_radius = max(
            float(value.rad()) for value in multiplier_coefficients
        )
        maximum_residual_radius = max(
            float(value.rad()) for value in (base_residual, *substituted_residuals)
        )
    finally:
        ctx.prec = previous
    return Chapter6ArbFixedMassDirectionJet(
        order=jet_order,
        direction_coordinates=normalized_coordinates,
        length_cutoff=cutoff,
        precision_bits=precision,
        spectral_gap_lower=final_tail.spectral_gap_lower,
        infinite_geometric_split_length=geometric_split,
        lambda0_domain_ball=lambda_domain,
        lambda0_newton_image_ball=lambda_newton_image,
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
        substituted_mass_residual_balls=tuple(substituted_residuals),
        all_length_susceptibility_ball=susceptibility,
        normalized_second_derivative_ball=normalized_second,
        normalized_third_derivative_ball=normalized_third,
        normalized_fourth_derivative_ball=normalized_fourth,
        mass_residuals_enclosed=tuple(residual_gates),
        maximum_multiplier_radius=maximum_multiplier_radius,
        maximum_mass_residual_radius=maximum_residual_radius,
        lambda0_interval_newton_enclosed=lambda_newton_enclosed,
        base_mass_enclosed=base_mass_enclosed,
        susceptibility_positive=susceptibility_positive,
        fixed_mass_direction_jet_enclosed=direction_enclosed,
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
            if direction_enclosed
            else "chapter6_arb_fixed_mass_direction_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_fixed_mass_p2_jet(
    generator: object,
    p2_gaunt_matrix: object,
    interaction_weight: float,
    lambda_effective: float,
    activity_prefactor: float,
    target_molecular_density: float,
    spectral_gap_lower: float,
    length_cutoff: int = 200,
    precision_bits: int = 128,
) -> Chapter6ArbFixedMassP2Jet:
    """Enclose the fixed-mass multiplier jet along the whitened P2 path."""

    result = evaluate_chapter6_arb_fixed_mass_direction_jet(
        generator=generator,
        gaunt_matrices=(p2_gaunt_matrix,),
        interaction_weights=(interaction_weight,),
        direction_coordinates=(1.0,),
        lambda_effective=lambda_effective,
        activity_prefactor=activity_prefactor,
        target_molecular_density=target_molecular_density,
        spectral_gap_lower=spectral_gap_lower,
        length_cutoff=length_cutoff,
        precision_bits=precision_bits,
    )
    return Chapter6ArbFixedMassP2Jet(
        length_cutoff=result.length_cutoff,
        precision_bits=result.precision_bits,
        spectral_gap_lower=result.spectral_gap_lower,
        lambda0_domain_ball=result.lambda0_domain_ball,
        lambda0_newton_image_ball=result.lambda0_newton_image_ball,
        target_molecular_density_ball=result.target_molecular_density_ball,
        multiplier_coefficient_balls=result.multiplier_coefficient_balls,
        multiplier_derivative_balls=result.multiplier_derivative_balls,
        finite_aggregate_coefficient_balls=(result.finite_aggregate_coefficient_balls),
        aggregate_coefficient_tail_bounds=(result.aggregate_coefficient_tail_bounds),
        finite_mass_coefficient_balls=result.finite_mass_coefficient_balls,
        mass_coefficient_tail_bounds=result.mass_coefficient_tail_bounds,
        base_mass_residual_ball=result.base_mass_residual_ball,
        substituted_mass_residual_balls=(result.substituted_mass_residual_balls),
        all_length_susceptibility_ball=result.all_length_susceptibility_ball,
        mass_residuals_enclosed=result.mass_residuals_enclosed,
        maximum_multiplier_radius=result.maximum_multiplier_radius,
        maximum_mass_residual_radius=result.maximum_mass_residual_radius,
        lambda0_interval_newton_enclosed=(result.lambda0_interval_newton_enclosed),
        base_mass_enclosed=result.base_mass_enclosed,
        susceptibility_positive=result.susceptibility_positive,
        p2_fixed_mass_multiplier_jet_enclosed=result.closed,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_fixed_mass_p2_jet_closed"
            if result.closed
            else "chapter6_arb_fixed_mass_p2_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_p2_center_fourth_response(
    fixed_mass_jet: Chapter6ArbFixedMassP2Jet,
    working_energy_radius: float,
    outward_tensor_variation_allowance: float,
) -> Chapter6ArbP2CenterFourthResponse:
    """Enclose the center P2 fourth response and its conservative charge."""

    if not isinstance(fixed_mass_jet, Chapter6ArbFixedMassP2Jet):
        raise TypeError("fixed_mass_jet must be a Chapter6ArbFixedMassP2Jet")
    if not fixed_mass_jet.closed:
        raise ValueError("fixed_mass_jet must be closed")
    energy_radius = _positive_real(
        working_energy_radius,
        "working_energy_radius",
    )
    allowance = _positive_real(
        outward_tensor_variation_allowance,
        "outward_tensor_variation_allowance",
    )
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = fixed_mass_jet.precision_bits
        aggregate_fourth = fixed_mass_jet.finite_aggregate_coefficient_balls[
            4
        ] + _symmetric_tail_interval(
            fixed_mass_jet.aggregate_coefficient_tail_bounds[4],
            arb,
        )
        transformed = (
            aggregate_fourth
            + fixed_mass_jet.target_molecular_density_ball
            * fixed_mass_jet.multiplier_coefficient_balls[4]
        )
        normalized_fourth = (
            math.factorial(4)
            * transformed
            / fixed_mass_jet.target_molecular_density_ball
        )
        diagonal_upper = _outward_float_upper(abs(normalized_fourth))
    finally:
        ctx.prec = previous
    polarization = math.nextafter(4.0**4 / math.factorial(4), math.inf)
    multilinear = _outward_positive_product(polarization, diagonal_upper)
    charge = _outward_positive_product(multilinear, energy_radius)
    remaining = math.nextafter(allowance - charge, -math.inf)
    enclosed = bool(
        normalized_fourth.is_finite()
        and diagonal_upper > 0.0
        and multilinear > diagonal_upper
    )
    budget_positive = bool(enclosed and remaining > 0.0)
    return Chapter6ArbP2CenterFourthResponse(
        transformed_potential_coefficient_ball=transformed,
        normalized_fourth_derivative_ball=normalized_fourth,
        diagonal_fourth_derivative_upper_bound=diagonal_upper,
        polarization_constant=polarization,
        multilinear_fourth_derivative_upper_bound=multilinear,
        working_energy_radius=energy_radius,
        p2_tensor_variation_charge=charge,
        outward_tensor_variation_allowance=allowance,
        remaining_outward_allowance=remaining,
        p2_center_fourth_response_enclosed=enclosed,
        p2_outward_budget_positive=budget_positive,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_p2_center_fourth_response_closed"
            if budget_positive
            else "chapter6_arb_p2_center_fourth_response_not_closed"
        ),
    )


def _zero_matrix(block_size: int, arb_mat: Any) -> Any:
    return arb_mat(block_size, block_size)


def _identity_matrix(block_size: int, arb_mat: Any) -> Any:
    identity = arb_mat(block_size, block_size)
    for index in range(block_size):
        identity[index, index] = 1
    return identity


def _arb_matrix_series_product(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
    arb_mat: Any,
) -> tuple[Any, ...]:
    order = min(len(left), len(right)) - 1
    block_size = left[0].nrows()
    result = []
    for coefficient_order in range(order + 1):
        coefficient = _zero_matrix(block_size, arb_mat)
        for left_order in range(coefficient_order + 1):
            coefficient += left[left_order] * right[coefficient_order - left_order]
        result.append(coefficient)
    return tuple(result)


def _arb_matrix_series_add(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
) -> tuple[Any, ...]:
    return tuple(
        left_value + right_value for left_value, right_value in zip(left, right)
    )


def _arb_matrix_series_scale(
    coefficients: tuple[Any, ...],
    scalar: int,
) -> tuple[Any, ...]:
    return tuple(scalar * value for value in coefficients)


def _arb_matrix_power_sums_binary(
    blocks: tuple[Any, ...],
    length: int,
    arb_mat: Any,
) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    if length == 1:
        return blocks, blocks, blocks, blocks
    half = length // 2
    power, aggregate, mass, second = _arb_matrix_power_sums_binary(
        blocks,
        half,
        arb_mat,
    )
    power_even = _arb_matrix_series_product(power, power, arb_mat)
    shifted_aggregate = _arb_matrix_series_product(power, aggregate, arb_mat)
    aggregate_even = _arb_matrix_series_add(aggregate, shifted_aggregate)
    shifted_mass = _arb_matrix_series_product(
        power,
        _arb_matrix_series_add(
            _arb_matrix_series_scale(aggregate, half),
            mass,
        ),
        arb_mat,
    )
    mass_even = _arb_matrix_series_add(mass, shifted_mass)
    shifted_second = _arb_matrix_series_product(
        power,
        _arb_matrix_series_add(
            _arb_matrix_series_add(
                _arb_matrix_series_scale(aggregate, half**2),
                _arb_matrix_series_scale(mass, 2 * half),
            ),
            second,
        ),
        arb_mat,
    )
    second_even = _arb_matrix_series_add(second, shifted_second)
    if length % 2 == 0:
        return power_even, aggregate_even, mass_even, second_even
    power_odd = _arb_matrix_series_product(power_even, blocks, arb_mat)
    aggregate_odd = _arb_matrix_series_add(aggregate_even, power_odd)
    mass_odd = _arb_matrix_series_add(
        mass_even,
        _arb_matrix_series_scale(power_odd, length),
    )
    second_odd = _arb_matrix_series_add(
        second_even,
        _arb_matrix_series_scale(power_odd, length**2),
    )
    return power_odd, aggregate_odd, mass_odd, second_odd


def evaluate_chapter6_arb_finite_length_mass_jet_binary(
    unit_coefficient_blocks: object,
    activity_ball: object,
    maximum_length: int,
    base_transfer_positive_definite: bool,
) -> Chapter6ArbFiniteLengthMassJet:
    """Evaluate the exact finite length sums by binary doubling identities."""

    terminal = _positive_integer(maximum_length, "maximum_length")
    if not isinstance(base_transfer_positive_definite, bool):
        raise TypeError("base_transfer_positive_definite must be a boolean")
    arb, arb_mat, _ = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        unit_coefficient_blocks,
        arb_mat,
    )
    if not isinstance(activity_ball, arb):
        raise TypeError("activity_ball must be an Arb scalar")
    if not activity_ball.is_finite() or float(activity_ball.lower()) <= 0.0:
        raise ValueError("activity_ball must be finite and positive")

    _, aggregate, mass, second = _arb_matrix_power_sums_binary(
        blocks,
        terminal,
        arb_mat,
    )
    aggregate_coefficients = tuple(activity_ball * matrix[0, 0] for matrix in aggregate)
    mass_coefficients = tuple(activity_ball * matrix[0, 0] for matrix in mass)
    susceptibility = activity_ball * second[0][0, 0]
    all_balls = (*aggregate_coefficients, *mass_coefficients, susceptibility)
    recurrence_closed = bool(all(value.is_finite() for value in all_balls))
    susceptibility_positive = bool(
        recurrence_closed and float(susceptibility.lower()) > 0.0
    )
    maximum_radius = max(float(value.rad()) for value in all_balls)
    closed = bool(
        recurrence_closed
        and base_transfer_positive_definite
        and susceptibility_positive
    )
    return Chapter6ArbFiniteLengthMassJet(
        order=len(blocks) - 1,
        block_size=blocks[0].nrows(),
        maximum_length=terminal,
        aggregate_coefficient_balls=aggregate_coefficients,
        mass_coefficient_balls=mass_coefficients,
        susceptibility_ball=susceptibility,
        maximum_mass_radius=maximum_radius,
        recurrence_closed=recurrence_closed,
        base_partitions_positive=base_transfer_positive_definite,
        susceptibility_positive=susceptibility_positive,
        p2_fixed_mass_multiplier_jet_enclosed=False,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_finite_length_mass_jet_closed"
            if closed
            else "chapter6_arb_finite_length_mass_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_infinite_length_mass_jet(
    unit_coefficient_blocks: object,
    activity_ball: object,
    spectral_gap_lower: float,
    geometric_split_length: int = 0,
) -> Chapter6ArbInfiniteLengthMassJet:
    """Sum aggregate and molecular-mass jets over ``n >= 1`` exactly.

    If ``M(t)`` is the one-segment transfer jet, the finite-modal identities
    ``sum M**n = M(I-M)**-1`` and
    ``sum n M**n = M(I-M)**-2`` remove the chain-length cutoff.  The supplied
    positive gap certifies ``rho(M(0)) < 1`` for the underlying self-adjoint
    transfer operator; Arb inversion then encloses the complete coefficient
    algebra.
    """

    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    split = _nonnegative_integer(
        geometric_split_length,
        "geometric_split_length",
    )
    arb, arb_mat, _ = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        unit_coefficient_blocks,
        arb_mat,
    )
    if not isinstance(activity_ball, arb):
        raise TypeError("activity_ball must be an Arb scalar")
    if not activity_ball.is_finite() or float(activity_ball.lower()) <= 0.0:
        raise ValueError("activity_ball must be finite and positive")

    order = len(blocks) - 1
    block_size = blocks[0].nrows()
    identity = _identity_matrix(block_size, arb_mat)
    base_resolvent = (identity - blocks[0]).inv()
    resolvent_coefficients = [base_resolvent]
    for coefficient_order in range(1, order + 1):
        forcing = _zero_matrix(block_size, arb_mat)
        for block_order in range(1, coefficient_order + 1):
            forcing += (
                blocks[block_order]
                * resolvent_coefficients[coefficient_order - block_order]
            )
        resolvent_coefficients.append(base_resolvent * forcing)
    resolvent_coefficients = tuple(resolvent_coefficients)

    squared_resolvent = _arb_matrix_series_product(
        resolvent_coefficients,
        resolvent_coefficients,
        arb_mat,
    )
    if split == 0:
        aggregate_matrices = _arb_matrix_series_product(
            blocks,
            resolvent_coefficients,
            arb_mat,
        )
        mass_matrices = _arb_matrix_series_product(
            blocks,
            squared_resolvent,
            arb_mat,
        )
        base_second_moment = (
            blocks[0]
            * (identity + blocks[0])
            * base_resolvent
            * base_resolvent
            * base_resolvent
        )
        certificate_matrices = (
            *resolvent_coefficients,
            *aggregate_matrices,
            *mass_matrices,
            base_second_moment,
        )
    else:
        zero_series = tuple(_zero_matrix(block_size, arb_mat) for _ in range(order + 1))
        identity_series = (
            identity,
            *tuple(_zero_matrix(block_size, arb_mat) for _ in range(order)),
        )
        powers = identity_series
        finite_aggregate = list(zero_series)
        finite_mass = list(zero_series)
        finite_second_moment = _zero_matrix(block_size, arb_mat)
        base_power = identity
        for length in range(1, split + 1):
            powers = _arb_matrix_series_product(powers, blocks, arb_mat)
            base_power = base_power * blocks[0]
            for coefficient_order, coefficient in enumerate(powers):
                finite_aggregate[coefficient_order] += coefficient
                finite_mass[coefficient_order] += length * coefficient
            finite_second_moment += length**2 * base_power
        next_power = _arb_matrix_series_product(powers, blocks, arb_mat)
        aggregate_tail = _arb_matrix_series_product(
            next_power,
            resolvent_coefficients,
            arb_mat,
        )
        mass_tail_factor = [(split + 1) * identity - split * blocks[0]] + [
            -split * block for block in blocks[1:]
        ]
        mass_tail = _arb_matrix_series_product(
            _arb_matrix_series_product(
                next_power,
                tuple(mass_tail_factor),
                arb_mat,
            ),
            squared_resolvent,
            arb_mat,
        )
        aggregate_matrices = tuple(
            finite + tail for finite, tail in zip(finite_aggregate, aggregate_tail)
        )
        mass_matrices = tuple(
            finite + tail for finite, tail in zip(finite_mass, mass_tail)
        )
        middle = -2 * split**2 - 2 * split + 1
        tail_polynomial = (
            (split + 1) ** 2 * identity
            + middle * blocks[0]
            + split**2 * blocks[0] * blocks[0]
        )
        next_base_power = base_power * blocks[0]
        base_second_moment = (
            finite_second_moment
            + next_base_power
            * tail_polynomial
            * base_resolvent
            * base_resolvent
            * base_resolvent
        )
        certificate_matrices = (
            *resolvent_coefficients,
            *powers,
            *next_power,
            *aggregate_tail,
            *mass_tail,
            *aggregate_matrices,
            *mass_matrices,
            base_second_moment,
        )
    aggregate_coefficients = tuple(
        activity_ball * matrix[0, 0] for matrix in aggregate_matrices
    )
    mass_coefficients = tuple(activity_ball * matrix[0, 0] for matrix in mass_matrices)
    susceptibility = activity_ball * base_second_moment[0, 0]
    all_entries = tuple(
        matrix[row, column]
        for matrix in certificate_matrices
        for row in range(block_size)
        for column in range(block_size)
    ) + (*aggregate_coefficients, *mass_coefficients, susceptibility)
    entries_finite = bool(all(entry.is_finite() for entry in all_entries))
    susceptibility_positive = bool(
        entries_finite and float(susceptibility.lower()) > 0.0
    )
    spectral_radius_upper = math.nextafter(math.exp(-gap), math.inf)
    convergence_certified = bool(entries_finite and 0.0 < spectral_radius_upper < 1.0)
    maximum_radius = max(
        float(value.rad())
        for value in (*aggregate_coefficients, *mass_coefficients, susceptibility)
    )
    closed = bool(convergence_certified and susceptibility_positive)
    return Chapter6ArbInfiniteLengthMassJet(
        order=order,
        block_size=block_size,
        spectral_gap_lower=gap,
        spectral_radius_upper_bound=spectral_radius_upper,
        geometric_split_length=split,
        aggregate_coefficient_balls=aggregate_coefficients,
        mass_coefficient_balls=mass_coefficients,
        susceptibility_ball=susceptibility,
        maximum_mass_radius=maximum_radius,
        resolvent_entries_finite=entries_finite,
        susceptibility_positive=susceptibility_positive,
        infinite_length_sum_certified=convergence_certified,
        fixed_mass_multiplier_jet_enclosed=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_infinite_length_mass_jet_closed"
            if closed
            else "chapter6_arb_infinite_length_mass_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_finite_length_mass_jet(
    unit_coefficient_blocks: object,
    activity_ball: object,
    maximum_length: int,
) -> Chapter6ArbFiniteLengthMassJet:
    """Sum molecular-mass jet coefficients through one finite chain length."""

    terminal = _positive_integer(maximum_length, "maximum_length")
    arb, arb_mat, _ = _load_flint()
    blocks = _validated_arb_coefficient_blocks(
        unit_coefficient_blocks,
        arb_mat,
    )
    if not isinstance(activity_ball, arb):
        raise TypeError("activity_ball must be an Arb scalar")
    if not activity_ball.is_finite() or float(activity_ball.lower()) <= 0.0:
        raise ValueError("activity_ball must be finite and positive")

    order = len(blocks) - 1
    block_size = blocks[0].nrows()
    powers = [_identity_matrix(block_size, arb_mat)] + [
        _zero_matrix(block_size, arb_mat) for _ in range(order)
    ]
    aggregate_coefficients = [arb(0) for _ in range(order + 1)]
    mass_coefficients = [arb(0) for _ in range(order + 1)]
    susceptibility = arb(0)
    base_positive = True
    for length in range(1, terminal + 1):
        next_powers = []
        for coefficient_order in range(order + 1):
            coefficient = _zero_matrix(block_size, arb_mat)
            for left_order in range(coefficient_order + 1):
                coefficient += (
                    powers[left_order] * blocks[coefficient_order - left_order]
                )
            next_powers.append(coefficient)
        powers = next_powers
        partition = powers[0][0, 0]
        base_positive = bool(base_positive and float(partition.lower()) > 0.0)
        for coefficient_order in range(order + 1):
            aggregate_coefficients[coefficient_order] += (
                activity_ball * powers[coefficient_order][0, 0]
            )
            mass_coefficients[coefficient_order] += (
                activity_ball * length * powers[coefficient_order][0, 0]
            )
        susceptibility += activity_ball * length**2 * partition

    all_balls = (*aggregate_coefficients, *mass_coefficients, susceptibility)
    recurrence_closed = bool(all(value.is_finite() for value in all_balls))
    susceptibility_positive = bool(
        recurrence_closed and float(susceptibility.lower()) > 0.0
    )
    maximum_radius = max(float(value.rad()) for value in all_balls)
    closed = bool(recurrence_closed and base_positive and susceptibility_positive)
    return Chapter6ArbFiniteLengthMassJet(
        order=order,
        block_size=block_size,
        maximum_length=terminal,
        aggregate_coefficient_balls=tuple(aggregate_coefficients),
        mass_coefficient_balls=tuple(mass_coefficients),
        susceptibility_ball=susceptibility,
        maximum_mass_radius=maximum_radius,
        recurrence_closed=recurrence_closed,
        base_partitions_positive=base_positive,
        susceptibility_positive=susceptibility_positive,
        p2_fixed_mass_multiplier_jet_enclosed=False,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_finite_length_mass_jet_closed"
            if closed
            else "chapter6_arb_finite_length_mass_jet_not_closed"
        ),
    )

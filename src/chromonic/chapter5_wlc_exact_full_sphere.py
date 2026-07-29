"""Exact retained real-spherical-harmonic Gaunt coefficients for Chapter 5.

The production full-sphere basis is normalized in ``dOmega/(4 pi)`` and uses
cosine modes for positive signed order and sine modes for negative signed
order.  This module evaluates the corresponding triple products without
angular quadrature.  The azimuthal integral and the associated-Legendre
polynomial integral are rational; only the normalization contributes a square
root, which is enclosed directly by Arb.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
from numbers import Integral
from typing import Any

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCExactRealGauntAtlas:
    """Finite retained Gaunt tensor with exact-coefficient Arb provenance."""

    maximum_degree: int
    dimension: int
    precision_bits: int
    input_ulps: int
    unique_coefficient_count: int
    mode_degrees: np.ndarray
    mode_orders: np.ndarray
    midpoint_tensors: np.ndarray
    maximum_exact_interval_radius: float
    maximum_binary64_input_radius: float
    maximum_imaginary_residual_upper: float
    every_exact_coefficient_enclosed: bool
    exact_retained_gaunt_transferred: bool
    exact_stationary_source_transferred: bool
    continuum_high_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension == len(self.mode_degrees)
            and self.dimension == len(self.mode_orders)
            and self.midpoint_tensors.shape
            == (self.dimension, self.dimension, self.dimension)
            and self.unique_coefficient_count
            == math.comb(self.dimension + 2, 3)
            and self.every_exact_coefficient_enclosed
            and self.exact_retained_gaunt_transferred
            and not self.exact_stationary_source_transferred
            and not self.continuum_high_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_exact_retained_real_gaunt_transferred"
        )


@dataclass(frozen=True)
class Chapter5WLCExactRetainedAxialOperator:
    """Retained axial generator and Onsager weights from exact Gaunt data."""

    maximum_degree: int
    dimension: int
    precision_bits: int
    input_ulps: int
    generator_midpoint: np.ndarray
    interaction_weight_midpoints: np.ndarray
    maximum_generator_exact_radius: float
    maximum_generator_input_radius: float
    maximum_weight_exact_radius: float
    maximum_weight_input_radius: float
    every_generator_entry_enclosed: bool
    every_interaction_weight_enclosed: bool
    exact_retained_operator_transferred: bool
    exact_stationary_source_transferred: bool
    continuum_high_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension >= 1
            and self.generator_midpoint.shape
            == (self.dimension, self.dimension)
            and self.interaction_weight_midpoints.shape
            == (self.dimension - 1,)
            and self.every_generator_entry_enclosed
            and self.every_interaction_weight_enclosed
            and self.exact_retained_operator_transferred
            and not self.exact_stationary_source_transferred
            and not self.continuum_high_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_exact_retained_axial_operator_transferred"
        )


@dataclass(frozen=True)
class Chapter5WLCExactSourceGeneratorTube:
    """Retained generator enclosure induced by a certified source rectangle."""

    maximum_degree: int
    maximum_source_degree: int
    dimension: int
    precision_bits: int
    low_energy_radius: float
    high_energy_radius: float
    low_source_degrees: tuple[int, ...]
    high_source_degrees: tuple[int, ...]
    generator_absolute_error_bounds: np.ndarray
    maximum_generator_absolute_error: float
    generator_error_row_sum_upper: float
    continuum_source_rectangle_certified: bool
    every_exact_source_coefficient_enclosed: bool
    exact_stationary_source_to_retained_generator_transferred: bool
    continuum_high_response_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension >= 1
            and self.generator_absolute_error_bounds.shape
            == (self.dimension, self.dimension)
            and self.maximum_source_degree == 2 * self.maximum_degree
            and self.continuum_source_rectangle_certified
            and self.every_exact_source_coefficient_enclosed
            and self.exact_stationary_source_to_retained_generator_transferred
            and math.isfinite(self.maximum_generator_absolute_error)
            and self.maximum_generator_absolute_error >= 0.0
            and math.isfinite(self.generator_error_row_sum_upper)
            and self.generator_error_row_sum_upper >= 0.0
            and not self.continuum_high_response_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_exact_source_to_retained_generator_transferred"
        )


@dataclass(frozen=True)
class Chapter5WLCExactAxialSourceDirections:
    """Exact retained multiplication matrices for axial source modes."""

    target_maximum_degree: int
    source_degrees: tuple[int, ...]
    dimension: int
    precision_bits: int
    input_ulps: int
    midpoint_matrices: np.ndarray
    interaction_weight_midpoints: np.ndarray
    maximum_exact_direction_radius: float
    maximum_direction_input_radius: float
    maximum_exact_weight_radius: float
    maximum_weight_input_radius: float
    every_exact_direction_coefficient_enclosed: bool
    every_interaction_weight_enclosed: bool
    exact_axial_source_directions_transferred: bool
    continuum_high_response_tail_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension >= 1
            and len(self.source_degrees) >= 1
            and self.midpoint_matrices.shape
            == (
                len(self.source_degrees),
                self.dimension,
                self.dimension,
            )
            and self.interaction_weight_midpoints.shape
            == (len(self.source_degrees),)
            and self.every_exact_direction_coefficient_enclosed
            and self.every_interaction_weight_enclosed
            and self.exact_axial_source_directions_transferred
            and not self.continuum_high_response_tail_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter5_wlc_exact_axial_source_directions_transferred"
        )


def _integer_at_least(
    value: object,
    name: str,
    minimum: int,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an integer")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return integer


def _validated_mode_table(
    mode_degrees: object,
    mode_orders: object,
) -> tuple[np.ndarray, np.ndarray]:
    degrees = np.asarray(mode_degrees)
    orders = np.asarray(mode_orders)
    if degrees.ndim != 1 or orders.ndim != 1 or degrees.shape != orders.shape:
        raise ValueError("mode_degrees and mode_orders must have the same shape")
    if not len(degrees):
        raise ValueError("mode tables must be nonempty")
    if not np.issubdtype(degrees.dtype, np.integer):
        raise TypeError("mode_degrees must contain integers")
    if not np.issubdtype(orders.dtype, np.integer):
        raise TypeError("mode_orders must contain integers")
    degrees = np.asarray(degrees, dtype=int)
    orders = np.asarray(orders, dtype=int)
    if np.any(degrees < 0) or np.any(degrees % 2):
        raise ValueError("mode_degrees must be nonnegative and even")
    if np.any(np.abs(orders) > degrees):
        raise ValueError("mode_orders must obey abs(order) <= degree")
    pairs = tuple(zip(degrees.tolist(), orders.tolist()))
    if len(set(pairs)) != len(pairs):
        raise ValueError("mode degree-order pairs must be unique")
    if pairs[0] != (0, 0):
        raise ValueError("the constant (0,0) mode must be first")
    result_degrees = degrees.copy()
    result_orders = orders.copy()
    result_degrees.setflags(write=False)
    result_orders.setflags(write=False)
    return result_degrees, result_orders


def _poly_add(
    first: tuple[Fraction, ...],
    second: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    size = max(len(first), len(second))
    return tuple(
        (first[index] if index < len(first) else Fraction())
        + (second[index] if index < len(second) else Fraction())
        for index in range(size)
    )


def _poly_scale(
    polynomial: tuple[Fraction, ...],
    scalar: Fraction,
) -> tuple[Fraction, ...]:
    return tuple(scalar * value for value in polynomial)


def _poly_multiply(
    first: tuple[Fraction, ...],
    second: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    result = [Fraction()] * (len(first) + len(second) - 1)
    for first_index, first_value in enumerate(first):
        for second_index, second_value in enumerate(second):
            result[first_index + second_index] += first_value * second_value
    return tuple(result)


def _poly_power(
    polynomial: tuple[Fraction, ...],
    exponent: int,
) -> tuple[Fraction, ...]:
    result = (Fraction(1),)
    for _ in range(exponent):
        result = _poly_multiply(result, polynomial)
    return result


def _legendre_polynomials(
    maximum_degree: int,
) -> tuple[tuple[Fraction, ...], ...]:
    polynomials: list[tuple[Fraction, ...]] = [(Fraction(1),)]
    if maximum_degree == 0:
        return tuple(polynomials)
    polynomials.append((Fraction(), Fraction(1)))
    for degree in range(1, maximum_degree):
        first = _poly_scale(
            (Fraction(), *polynomials[degree]),
            Fraction(2 * degree + 1, degree + 1),
        )
        second = _poly_scale(
            polynomials[degree - 1],
            Fraction(-degree, degree + 1),
        )
        polynomials.append(_poly_add(first, second))
    return tuple(polynomials)


def _poly_derivative(
    polynomial: tuple[Fraction, ...],
    order: int,
) -> tuple[Fraction, ...]:
    result = polynomial
    for _ in range(order):
        result = tuple(
            index * result[index] for index in range(1, len(result))
        )
    return result


def _azimuth_coefficients(
    signed_order: int,
) -> dict[int, tuple[Fraction, Fraction]]:
    if signed_order == 0:
        return {0: (Fraction(1), Fraction())}
    magnitude = abs(signed_order)
    if signed_order > 0:
        return {
            magnitude: (Fraction(1, 2), Fraction()),
            -magnitude: (Fraction(1, 2), Fraction()),
        }
    return {
        magnitude: (Fraction(), Fraction(-1, 2)),
        -magnitude: (Fraction(), Fraction(1, 2)),
    }


def _complex_fraction_product(
    first: tuple[Fraction, Fraction],
    second: tuple[Fraction, Fraction],
) -> tuple[Fraction, Fraction]:
    return (
        first[0] * second[0] - first[1] * second[1],
        first[0] * second[1] + first[1] * second[0],
    )


def _azimuth_average(
    signed_orders: tuple[int, int, int],
) -> tuple[Fraction, Fraction]:
    coefficients = {0: (Fraction(1), Fraction())}
    for signed_order in signed_orders:
        updated: dict[int, tuple[Fraction, Fraction]] = {}
        for first_frequency, first_value in coefficients.items():
            for second_frequency, second_value in _azimuth_coefficients(
                signed_order
            ).items():
                frequency = first_frequency + second_frequency
                product = _complex_fraction_product(first_value, second_value)
                prior = updated.get(frequency, (Fraction(), Fraction()))
                updated[frequency] = (
                    prior[0] + product[0],
                    prior[1] + product[1],
                )
        coefficients = updated
    return coefficients.get(0, (Fraction(), Fraction()))


def _exact_real_gaunt_ball(
    *,
    degrees: tuple[int, int, int],
    orders: tuple[int, int, int],
    legendre: tuple[tuple[Fraction, ...], ...],
    arb: Any,
) -> tuple[Any, Any]:
    azimuth_real, azimuth_imaginary = _azimuth_average(orders)
    if azimuth_real == 0 and azimuth_imaginary == 0:
        return arb(0), arb(0)
    if azimuth_imaginary != 0:
        raise RuntimeError("a real harmonic triple has nonreal azimuth average")

    magnitudes = tuple(abs(order) for order in orders)
    magnitude_sum = sum(magnitudes)
    if magnitude_sum % 2:
        raise RuntimeError("nonzero azimuth average has odd total magnitude")
    polynomial = (Fraction(1),)
    normalization_squared = Fraction(1)
    for degree, magnitude in zip(degrees, magnitudes):
        polynomial = _poly_multiply(
            polynomial,
            _poly_derivative(legendre[degree], magnitude),
        )
        normalization_squared *= Fraction(
            (2 * degree + 1) * math.factorial(degree - magnitude),
            math.factorial(degree + magnitude),
        )
        if magnitude:
            normalization_squared *= 2
    polynomial = _poly_multiply(
        polynomial,
        _poly_power(
            (Fraction(1), Fraction(), Fraction(-1)),
            magnitude_sum // 2,
        ),
    )
    if magnitude_sum % 2:
        polynomial = _poly_scale(polynomial, Fraction(-1))
    polar_average = sum(
        (
            coefficient / (power + 1)
            for power, coefficient in enumerate(polynomial)
            if power % 2 == 0
        ),
        Fraction(),
    )
    rational = azimuth_real * polar_average
    if rational == 0:
        return arb(0), arb(0)
    normalization = (
        arb(normalization_squared.numerator)
        / arb(normalization_squared.denominator)
    ).sqrt()
    value = (
        arb(rational.numerator)
        / arb(rational.denominator)
        * normalization
    )
    return value, arb(0)


def _exact_binary64_ball(value: float, arb: Any) -> Any:
    numerator, denominator = float(value).as_integer_ratio()
    return arb(numerator) / arb(denominator)


def _positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite positive real scalar")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{name} must be a finite positive real scalar"
        ) from error
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _even_degree_control(
    value: object,
    name: str,
    minimum: int,
) -> int:
    degree = _integer_at_least(value, name, minimum)
    if degree % 2:
        raise ValueError(f"{name} must be even")
    return degree


def _exact_onsager_weight_ball(
    degree: int,
    density_ball: Any,
    arb: Any,
) -> Any:
    half_degree = degree // 2
    ratio = Fraction(
        math.factorial(2 * half_degree)
        * math.factorial(2 * half_degree - 2),
        2 ** (4 * half_degree + 1)
        * math.factorial(half_degree) ** 2
        * math.factorial(half_degree - 1)
        * math.factorial(half_degree + 1),
    )
    return (
        2
        * density_ball
        * arb.pi()
        * arb(ratio.numerator)
        / arb(ratio.denominator)
    )


def _outward_upper(value: Any) -> float:
    upper = float(value.upper())
    return 0.0 if upper == 0.0 else math.nextafter(upper, math.inf)


def evaluate_chapter5_wlc_exact_axial_source_directions(
    *,
    mode_degrees: object,
    mode_orders: object,
    source_degrees: object,
    molecular_density: float,
    precision_bits: int = 128,
    input_ulps: int = 1,
) -> Chapter5WLCExactAxialSourceDirections:
    """Build exact axial-source insertions on one signed-order block."""

    degrees, orders = _validated_mode_table(mode_degrees, mode_orders)
    if isinstance(source_degrees, (str, bytes)):
        raise TypeError("source_degrees must be an even integer sequence")
    try:
        source_values = tuple(source_degrees)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "source_degrees must be an even integer sequence"
        ) from error
    if not source_values:
        raise ValueError("source_degrees must not be empty")
    sources = tuple(
        _even_degree_control(value, "source_degrees entry", 2)
        for value in source_values
    )
    if tuple(sorted(set(sources))) != sources:
        raise ValueError(
            "source_degrees must be strictly increasing and unique"
        )
    density = _positive_finite_float(
        molecular_density,
        "molecular_density",
    )
    precision = _integer_at_least(precision_bits, "precision_bits", 64)
    ulps = _integer_at_least(input_ulps, "input_ulps", 1)
    dimension = len(degrees)
    matrices = np.zeros(
        (len(sources), dimension, dimension),
        dtype=float,
    )
    weights = np.zeros(len(sources), dtype=float)
    maximum_exact_direction_radius = 0.0
    maximum_direction_input_radius = 0.0
    maximum_exact_weight_radius = 0.0
    maximum_weight_input_radius = 0.0
    every_direction = True
    every_weight = True
    legendre = _legendre_polynomials(
        max(int(np.max(degrees)), max(sources))
    )

    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        density_ball = _exact_binary64_ball(density, arb)
        for source_index, source_degree in enumerate(sources):
            for row in range(dimension):
                for column in range(row + 1):
                    if int(orders[row]) != int(orders[column]):
                        continue
                    if source_degree > int(
                        degrees[row] + degrees[column]
                    ):
                        continue
                    exact, imaginary = _exact_real_gaunt_ball(
                        degrees=(
                            source_degree,
                            int(degrees[row]),
                            int(degrees[column]),
                        ),
                        orders=(
                            0,
                            int(orders[row]),
                            int(orders[column]),
                        ),
                        legendre=legendre,
                        arb=arb,
                    )
                    center = float(exact.mid())
                    input_ball = chapter6_enclose_binary64(center, ulps)
                    matrices[source_index, row, column] = center
                    matrices[source_index, column, row] = center
                    maximum_exact_direction_radius = max(
                        maximum_exact_direction_radius,
                        float(exact.rad()),
                    )
                    maximum_direction_input_radius = max(
                        maximum_direction_input_radius,
                        float(input_ball.rad()),
                    )
                    every_direction = bool(
                        every_direction
                        and exact.is_finite()
                        and imaginary.contains(0)
                        and input_ball.contains(exact)
                    )
            exact_weight = _exact_onsager_weight_ball(
                source_degree,
                density_ball,
                arb,
            )
            weight_center = float(exact_weight.mid())
            weight_input = chapter6_enclose_binary64(
                weight_center,
                ulps,
            )
            weights[source_index] = weight_center
            maximum_exact_weight_radius = max(
                maximum_exact_weight_radius,
                float(exact_weight.rad()),
            )
            maximum_weight_input_radius = max(
                maximum_weight_input_radius,
                float(weight_input.rad()),
            )
            every_weight = bool(
                every_weight
                and exact_weight.is_finite()
                and float(exact_weight.lower()) > 0.0
                and weight_input.contains(exact_weight)
            )
    finally:
        ctx.prec = previous_precision

    matrices.setflags(write=False)
    weights.setflags(write=False)
    transferred = bool(every_direction and every_weight)
    return Chapter5WLCExactAxialSourceDirections(
        target_maximum_degree=int(np.max(degrees)),
        source_degrees=sources,
        dimension=dimension,
        precision_bits=precision,
        input_ulps=ulps,
        midpoint_matrices=matrices,
        interaction_weight_midpoints=weights,
        maximum_exact_direction_radius=maximum_exact_direction_radius,
        maximum_direction_input_radius=maximum_direction_input_radius,
        maximum_exact_weight_radius=maximum_exact_weight_radius,
        maximum_weight_input_radius=maximum_weight_input_radius,
        every_exact_direction_coefficient_enclosed=every_direction,
        every_interaction_weight_enclosed=every_weight,
        exact_axial_source_directions_transferred=transferred,
        continuum_high_response_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_exact_axial_source_directions_transferred"
            if transferred
            else "chapter5_wlc_exact_axial_source_directions_open"
        ),
    )


def evaluate_chapter5_wlc_exact_source_generator_tube(
    *,
    mode_degrees: object,
    mode_orders: object,
    molecular_density: float,
    low_energy_radius: float,
    high_energy_radius: float,
    low_maximum_degree: int = 8,
    high_minimum_degree: int = 10,
    continuum_source_rectangle_certified: bool,
    precision_bits: int = 128,
) -> Chapter5WLCExactSourceGeneratorTube:
    """Map two source energy balls to a retained generator interval.

    For each retained matrix entry, Cauchy--Schwarz is applied separately to
    the certified low and high source balls.  The exact triple-product
    selection rule makes source degrees above ``l_a+l_b`` vanish, so all
    continuum source harmonics affecting the retained matrix are included by
    summing through twice the retained maximum degree.
    """

    degrees, orders = _validated_mode_table(mode_degrees, mode_orders)
    density = _positive_finite_float(
        molecular_density,
        "molecular_density",
    )
    low_radius = _positive_finite_float(
        low_energy_radius,
        "low_energy_radius",
    )
    high_radius = _positive_finite_float(
        high_energy_radius,
        "high_energy_radius",
    )
    low_maximum = _even_degree_control(
        low_maximum_degree,
        "low_maximum_degree",
        2,
    )
    high_minimum = _even_degree_control(
        high_minimum_degree,
        "high_minimum_degree",
        4,
    )
    if high_minimum != low_maximum + 2:
        raise ValueError(
            "high_minimum_degree must immediately follow low_maximum_degree"
        )
    if not isinstance(continuum_source_rectangle_certified, bool):
        raise TypeError(
            "continuum_source_rectangle_certified must be boolean"
        )
    precision = _integer_at_least(precision_bits, "precision_bits", 64)
    maximum_degree = int(np.max(degrees))
    maximum_source_degree = 2 * maximum_degree
    if low_maximum > maximum_source_degree:
        raise ValueError(
            "low_maximum_degree exceeds the retained multiplication support"
        )
    low_source_degrees = tuple(
        range(2, min(low_maximum, maximum_source_degree) + 1, 2)
    )
    high_source_degrees = tuple(
        range(high_minimum, maximum_source_degree + 1, 2)
    )
    legendre = _legendre_polynomials(maximum_source_degree)
    dimension = len(degrees)
    errors = np.zeros((dimension, dimension), dtype=float)
    every_exact = True

    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        density_ball = _exact_binary64_ball(density, arb)
        low_radius_ball = _exact_binary64_ball(low_radius, arb)
        high_radius_ball = _exact_binary64_ball(high_radius, arb)
        weights = {
            degree: _exact_onsager_weight_ball(
                degree,
                density_ball,
                arb,
            )
            for degree in (*low_source_degrees, *high_source_degrees)
        }
        for row in range(dimension):
            for column in range(row + 1):
                if int(orders[row]) != int(orders[column]):
                    continue
                sums = []
                for source_degrees in (
                    low_source_degrees,
                    high_source_degrees,
                ):
                    square_sum = arb(0)
                    for source_degree in source_degrees:
                        if source_degree > int(
                            degrees[row] + degrees[column]
                        ):
                            continue
                        gaunt, imaginary = _exact_real_gaunt_ball(
                            degrees=(
                                source_degree,
                                int(degrees[row]),
                                int(degrees[column]),
                            ),
                            orders=(
                                0,
                                int(orders[row]),
                                int(orders[column]),
                            ),
                            legendre=legendre,
                            arb=arb,
                        )
                        every_exact = bool(
                            every_exact
                            and gaunt.is_finite()
                            and imaginary.contains(0)
                        )
                        square_sum += weights[source_degree] * gaunt * gaunt
                    if float(square_sum.lower()) < 0.0:
                        raise RuntimeError(
                            "source generator square sum became negative"
                        )
                    sums.append(square_sum.sqrt())
                bound = (
                    low_radius_ball * sums[0]
                    + high_radius_ball * sums[1]
                )
                upper = _outward_upper(bound)
                errors[row, column] = upper
                errors[column, row] = upper
    finally:
        ctx.prec = previous_precision

    maximum_error = float(np.max(errors))
    row_sum_upper = math.nextafter(
        max(
            (
                math.nextafter(
                    math.fsum(float(value) for value in row),
                    math.inf,
                )
                for row in errors
            ),
            default=0.0,
        ),
        math.inf,
    )
    errors.setflags(write=False)
    transferred = bool(
        continuum_source_rectangle_certified and every_exact
    )
    return Chapter5WLCExactSourceGeneratorTube(
        maximum_degree=maximum_degree,
        maximum_source_degree=maximum_source_degree,
        dimension=dimension,
        precision_bits=precision,
        low_energy_radius=low_radius,
        high_energy_radius=high_radius,
        low_source_degrees=low_source_degrees,
        high_source_degrees=high_source_degrees,
        generator_absolute_error_bounds=errors,
        maximum_generator_absolute_error=maximum_error,
        generator_error_row_sum_upper=row_sum_upper,
        continuum_source_rectangle_certified=(
            continuum_source_rectangle_certified
        ),
        every_exact_source_coefficient_enclosed=every_exact,
        exact_stationary_source_to_retained_generator_transferred=transferred,
        continuum_high_response_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_exact_source_to_retained_generator_transferred"
            if transferred
            else "chapter5_wlc_exact_source_to_retained_generator_open"
        ),
    )


def evaluate_chapter5_wlc_exact_retained_axial_operator(
    *,
    mode_degrees: object,
    mode_orders: object,
    field_coefficients: object,
    molecular_density: float,
    persistence_length: float,
    gaunt_atlas: Chapter5WLCExactRealGauntAtlas,
    precision_bits: int = 128,
    input_ulps: int = 1,
) -> Chapter5WLCExactRetainedAxialOperator:
    """Recenter exact retained operator entries into certified input balls."""

    degrees, orders = _validated_mode_table(mode_degrees, mode_orders)
    precision = _integer_at_least(precision_bits, "precision_bits", 64)
    ulps = _integer_at_least(input_ulps, "input_ulps", 1)
    density = _positive_finite_float(
        molecular_density,
        "molecular_density",
    )
    persistence = _positive_finite_float(
        persistence_length,
        "persistence_length",
    )
    if (
        not isinstance(gaunt_atlas, Chapter5WLCExactRealGauntAtlas)
        or not gaunt_atlas.closed
    ):
        raise ValueError("gaunt_atlas must be a closed exact Gaunt atlas")
    if not (
        np.array_equal(degrees, gaunt_atlas.mode_degrees)
        and np.array_equal(orders, gaunt_atlas.mode_orders)
    ):
        raise ValueError("gaunt_atlas must match the retained mode table")
    field = np.asarray(field_coefficients, dtype=float)
    if field.shape != (len(degrees) - 1,) or np.any(~np.isfinite(field)):
        raise ValueError(
            "field_coefficients must contain every retained nonconstant mode"
        )
    if np.any(field[orders[1:] != 0] != 0.0):
        raise ValueError("field_coefficients must be exactly axisymmetric")

    dimension = len(degrees)
    maximum_degree = int(np.max(degrees))
    legendre = _legendre_polynomials(maximum_degree)
    generator = np.zeros((dimension, dimension), dtype=float)
    weights = np.zeros(dimension - 1, dtype=float)
    generator_exact_radii: list[float] = []
    generator_input_radii: list[float] = []
    weight_exact_radii: list[float] = []
    weight_input_radii: list[float] = []
    generator_enclosed = True
    weights_enclosed = True

    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        persistence_ball = _exact_binary64_ball(persistence, arb)
        nonzero_field_indices = tuple(
            int(index)
            for index in np.flatnonzero(field)
        )
        field_balls = {
            index: _exact_binary64_ball(float(field[index]), arb)
            for index in nonzero_field_indices
        }
        for row in range(dimension):
            for column in range(row + 1):
                exact = arb(0)
                if row == column:
                    exact -= (
                        arb(int(degrees[row] * (degrees[row] + 1)))
                        / (2 * persistence_ball)
                    )
                for field_index in nonzero_field_indices:
                    gaunt, imaginary = _exact_real_gaunt_ball(
                        degrees=(
                            int(degrees[field_index + 1]),
                            int(degrees[row]),
                            int(degrees[column]),
                        ),
                        orders=(
                            int(orders[field_index + 1]),
                            int(orders[row]),
                            int(orders[column]),
                        ),
                        legendre=legendre,
                        arb=arb,
                    )
                    if not imaginary.contains(0):
                        raise RuntimeError(
                            "exact real Gaunt coefficient became nonreal"
                        )
                    exact -= field_balls[field_index] * gaunt
                center = float(exact.mid())
                input_ball = chapter6_enclose_binary64(center, ulps)
                generator_enclosed = bool(
                    generator_enclosed and input_ball.contains(exact)
                )
                generator_exact_radii.append(float(exact.rad()))
                generator_input_radii.append(float(input_ball.rad()))
                generator[row, column] = center
                generator[column, row] = center

        density_ball = _exact_binary64_ball(density, arb)
        for index, degree in enumerate(degrees[1:]):
            exact = _exact_onsager_weight_ball(
                int(degree),
                density_ball,
                arb,
            )
            center = float(exact.mid())
            input_ball = chapter6_enclose_binary64(center, ulps)
            weights_enclosed = bool(
                weights_enclosed and input_ball.contains(exact)
            )
            weight_exact_radii.append(float(exact.rad()))
            weight_input_radii.append(float(input_ball.rad()))
            weights[index] = center
    finally:
        ctx.prec = previous_precision

    generator.setflags(write=False)
    weights.setflags(write=False)
    transferred = bool(
        gaunt_atlas.exact_retained_gaunt_transferred
        and generator_enclosed
        and weights_enclosed
    )
    return Chapter5WLCExactRetainedAxialOperator(
        maximum_degree=maximum_degree,
        dimension=dimension,
        precision_bits=precision,
        input_ulps=ulps,
        generator_midpoint=generator,
        interaction_weight_midpoints=weights,
        maximum_generator_exact_radius=max(
            generator_exact_radii,
            default=0.0,
        ),
        maximum_generator_input_radius=max(
            generator_input_radii,
            default=0.0,
        ),
        maximum_weight_exact_radius=max(
            weight_exact_radii,
            default=0.0,
        ),
        maximum_weight_input_radius=max(
            weight_input_radii,
            default=0.0,
        ),
        every_generator_entry_enclosed=generator_enclosed,
        every_interaction_weight_enclosed=weights_enclosed,
        exact_retained_operator_transferred=transferred,
        exact_stationary_source_transferred=False,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_exact_retained_axial_operator_transferred"
            if transferred
            else "chapter5_wlc_exact_retained_axial_operator_open"
        ),
    )


def evaluate_chapter5_wlc_exact_real_gaunt_atlas(
    *,
    mode_degrees: object,
    mode_orders: object,
    precision_bits: int = 128,
    input_ulps: int = 2,
) -> Chapter5WLCExactRealGauntAtlas:
    """Enclose every retained real-harmonic triple without quadrature."""

    degrees, orders = _validated_mode_table(mode_degrees, mode_orders)
    precision = _integer_at_least(precision_bits, "precision_bits", 64)
    ulps = _integer_at_least(input_ulps, "input_ulps", 1)
    dimension = len(degrees)
    maximum_degree = int(np.max(degrees))
    legendre = _legendre_polynomials(maximum_degree)
    midpoint = np.zeros((dimension, dimension, dimension), dtype=float)
    unique_count = 0
    exact_radii: list[float] = []
    input_radii: list[float] = []
    imaginary_uppers: list[float] = []
    every_enclosed = True

    arb, _, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        for first, second, third in itertools.combinations_with_replacement(
            range(dimension),
            3,
        ):
            unique_count += 1
            exact, imaginary = _exact_real_gaunt_ball(
                degrees=(
                    int(degrees[first]),
                    int(degrees[second]),
                    int(degrees[third]),
                ),
                orders=(
                    int(orders[first]),
                    int(orders[second]),
                    int(orders[third]),
                ),
                legendre=legendre,
                arb=arb,
            )
            center = float(exact.mid())
            input_ball = chapter6_enclose_binary64(center, ulps)
            enclosed = bool(input_ball.contains(exact))
            every_enclosed = bool(every_enclosed and enclosed)
            exact_radii.append(float(exact.rad()))
            input_radii.append(float(input_ball.rad()))
            imaginary_uppers.append(float(abs(imaginary).upper()))
            for permutation in set(
                itertools.permutations((first, second, third))
            ):
                midpoint[permutation] = center
    finally:
        ctx.prec = previous_precision

    midpoint.setflags(write=False)
    transferred = bool(
        every_enclosed
        and unique_count == math.comb(dimension + 2, 3)
        and max(imaginary_uppers, default=0.0) == 0.0
    )
    return Chapter5WLCExactRealGauntAtlas(
        maximum_degree=maximum_degree,
        dimension=dimension,
        precision_bits=precision,
        input_ulps=ulps,
        unique_coefficient_count=unique_count,
        mode_degrees=degrees,
        mode_orders=orders,
        midpoint_tensors=midpoint,
        maximum_exact_interval_radius=max(exact_radii, default=0.0),
        maximum_binary64_input_radius=max(input_radii, default=0.0),
        maximum_imaginary_residual_upper=max(
            imaginary_uppers,
            default=0.0,
        ),
        every_exact_coefficient_enclosed=every_enclosed,
        exact_retained_gaunt_transferred=transferred,
        exact_stationary_source_transferred=False,
        continuum_high_tail_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_exact_retained_real_gaunt_transferred"
            if transferred
            else "chapter5_wlc_exact_retained_real_gaunt_open"
        ),
    )

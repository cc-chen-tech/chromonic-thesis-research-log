"""Rigorous finite-Galerkin enclosure of the P20 represented source tail.

This module deliberately proves only a finite-dimensional statement.  The
matrix exponential, resolvent, Fréchet derivative, Gaunt contractions, and
Onsager energy norm are evaluated with Arb balls.  A separate operator-tail
argument is still required before the result can be promoted from the
P22--P400 Galerkin problem to the infinite continuous-angle source.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import _exact_generator
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCArbFiniteRepresentedTail:
    """Arb enclosure for the represented high modes of one finite generator."""

    source_maximum_degree: int
    retained_maximum_degree: int
    represented_maximum_degree: int
    represented_mode_count: int
    precision_bits: int
    persistence_length: float
    lambda_effective: float
    prescribed_molecular_density: float
    finite_molecular_density_lower: float
    finite_molecular_density_upper: float
    finite_molecular_density_direct_nearest: float
    mass_identity_defect_upper: float
    represented_energy_lower: float
    represented_energy_upper: float
    represented_energy_nearest: float
    exact_gaunt_enclosed: bool
    finite_galerkin_residual_enclosed: bool
    infinite_galerkin_transfer_enclosed: bool
    represented_interval_enclosed: bool
    multiplier_precision_sufficient: bool
    source_rectangle_transferred: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        """Whether the explicitly finite claim is closed, with later gates open."""

        return bool(
            self.source_maximum_degree > 0
            and self.source_maximum_degree
            <= self.retained_maximum_degree
            < self.represented_maximum_degree
            and self.represented_mode_count
            == (
                self.represented_maximum_degree
                - self.retained_maximum_degree
            )
            // 2
            and self.precision_bits >= 96
            and self.finite_molecular_density_lower > 0.0
            and self.finite_molecular_density_upper
            >= self.finite_molecular_density_lower
            and self.mass_identity_defect_upper >= 0.0
            and self.represented_energy_lower >= 0.0
            and self.represented_energy_upper
            >= self.represented_energy_lower
            and self.exact_gaunt_enclosed
            and self.finite_galerkin_residual_enclosed
            and not self.infinite_galerkin_transfer_enclosed
            and not self.represented_interval_enclosed
            and not self.multiplier_precision_sufficient
            and not self.source_rectangle_transferred
            and not self.thermodynamic_derivative_transfer
            and not self.joint_interval_newton
            and not self.continuous_coexistence_root_certified
            and self.status == "chapter5_wlc_finite_galerkin_tail_enclosed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _even_degree(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    degree = int(value)
    if degree < minimum or degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def _precision(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("precision_bits must be an integer")
    precision = int(value)
    if precision < 96:
        raise ValueError("precision_bits must be at least 96")
    return precision


def _arb_fraction(value: Fraction, arb: Any) -> Any:
    return arb(value.numerator) / arb(value.denominator)


def _exact_negative_onsager(degree: int, arb: Any) -> Any:
    """Return the positive Arb number ``-kappa_degree``."""

    n = degree // 2
    magnitude = Fraction(
        math.factorial(2 * n) * math.factorial(2 * n - 2),
        2 ** (4 * n + 1)
        * math.factorial(n) ** 2
        * math.factorial(n - 1)
        * math.factorial(n + 1),
    )
    return arb.pi() * _arb_fraction(magnitude, arb)


def _identity(dimension: int, arb: Any, arb_mat: Any) -> Any:
    result = arb_mat(dimension, dimension)
    for index in range(dimension):
        result[index, index] = arb(1)
    return result


def _bounds(value: Any) -> tuple[float, float]:
    return (
        math.nextafter(float(value.lower()), -math.inf),
        math.nextafter(float(value.upper()), math.inf),
    )


def _midpoint(value: Any) -> float:
    return float(value.mid())


def _abs_upper(value: Any) -> float:
    return math.nextafter(float(abs(value).upper()), math.inf)


def _frechet_population_matrix(
    *,
    shifted_generator: Any,
    resolvent_source: Any,
    arb_mat: Any,
) -> Any:
    """Return ``L_exp(B, z z^T)`` as one exact block exponential."""

    dimension = shifted_generator.nrows()
    block = arb_mat(2 * dimension, 2 * dimension)
    for row in range(dimension):
        for column in range(dimension):
            block[row, column] = shifted_generator[row, column]
            block[row, column + dimension] = (
                resolvent_source[row, 0]
                * resolvent_source[column, 0]
            )
            block[row + dimension, column + dimension] = (
                shifted_generator[row, column]
            )
    exponential = block.exp()
    result = arb_mat(dimension, dimension)
    for row in range(dimension):
        for column in range(dimension):
            result[row, column] = exponential[row, column + dimension]
    return result


def _initial_product_integral(first: int, second: int) -> Fraction:
    """Return the first nonzero Legendre product coefficient.

    For ``third=|first-second|`` the closed factorial expression is much
    cheaper than evaluating every Gaunt coefficient independently.
    """

    larger = max(first, second)
    smaller = min(first, second)
    difference = larger - smaller
    return Fraction(
        math.factorial(larger) ** 2
        * math.factorial(2 * difference)
        * math.factorial(2 * smaller),
        math.factorial(difference) ** 2
        * math.factorial(smaller) ** 2
        * math.factorial(2 * larger + 1),
    )


def _next_product_integral_ratio(
    first: int,
    second: int,
    third: int,
) -> Fraction:
    """Return ``I(first,second,third+2)/I(first,second,third)``."""

    half_sum = (first + second + third) // 2
    first_gap = half_sum - first
    second_gap = half_sum - second
    third_gap = half_sum - third
    if third_gap <= 0:
        raise ValueError("Legendre product recurrence has reached its end")
    numerator = (
        (half_sum + 1) ** 2
        * third_gap**2
        * (2 * first_gap + 2)
        * (2 * first_gap + 1)
        * (2 * second_gap + 2)
        * (2 * second_gap + 1)
    )
    denominator = (
        (2 * third_gap)
        * (2 * third_gap - 1)
        * (first_gap + 1) ** 2
        * (second_gap + 1) ** 2
        * (2 * half_sum + 3)
        * (2 * half_sum + 2)
    )
    return Fraction(numerator, denominator)


def _contract_population_modes(
    *,
    population_matrix: Any,
    retained_maximum_degree: int,
    represented_maximum_degree: int,
    arb: Any,
) -> list[Any]:
    """Contract all needed Gaunt directions using an exact recurrence."""

    dimension = population_matrix.nrows()
    if population_matrix.ncols() != dimension:
        raise ValueError("population_matrix must be square")
    generator_maximum_degree = 2 * (dimension - 1)
    normalizations = [
        arb(2 * degree + 1).sqrt()
        for degree in range(
            0,
            max(generator_maximum_degree, represented_maximum_degree) + 1,
            2,
        )
    ]
    modes = [
        arb(0)
        for _ in range(represented_maximum_degree // 2 + 1)
    ]
    for row in range(dimension):
        first = 2 * row
        for column in range(row, dimension):
            second = 2 * column
            third = abs(first - second)
            terminal = min(first + second, represented_maximum_degree)
            integral = _arb_fraction(
                _initial_product_integral(first, second),
                arb,
            )
            matrix_weight = (
                population_matrix[row, column]
                if row == column
                else (
                    population_matrix[row, column]
                    + population_matrix[column, row]
                )
            )
            common = (
                matrix_weight
                * normalizations[row]
                * normalizations[column]
            )
            while third <= terminal:
                if third > retained_maximum_degree:
                    modes[third // 2] += (
                        common
                        * normalizations[third // 2]
                        * integral
                    )
                if third + 2 > terminal:
                    break
                integral *= _arb_fraction(
                    _next_product_integral_ratio(
                        first,
                        second,
                        third,
                    ),
                    arb,
                )
                third += 2
    return modes


def certify_chapter5_wlc_arb_finite_represented_tail(
    *,
    field_coefficients: object,
    persistence_length: float,
    lambda_effective: float,
    molecular_density: float,
    retained_maximum_degree: int,
    represented_maximum_degree: int,
    precision_bits: int = 96,
) -> Chapter5WLCArbFiniteRepresentedTail:
    """Enclose the finite represented residual in interaction-energy norm.

    If ``B=A-lambda`` and ``R=(I-exp(B))^{-1}``, put ``z=R e_0``.  The
    molecular angular coefficient in direction ``G_l`` is

    ``M_l = z^T L_exp(B, G_l) z
          = Tr(L_exp(B, z z^T) G_l)``.

    Thus all represented coefficients require only one adjoint Fréchet block
    exponential.  Every operation below is performed in Arb arithmetic.
    """

    field = np.asarray(field_coefficients, dtype=float)
    if (
        field.ndim != 1
        or len(field) == 0
        or np.any(~np.isfinite(field))
    ):
        raise ValueError("field_coefficients must be a finite nonempty vector")
    persistence = _positive_real(persistence_length, "persistence_length")
    multiplier = _finite_real(lambda_effective, "lambda_effective")
    density = _positive_real(molecular_density, "molecular_density")
    retained = _even_degree(
        retained_maximum_degree,
        "retained_maximum_degree",
        2,
    )
    represented = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
        4,
    )
    source_degree = 2 * len(field)
    if retained < source_degree:
        raise ValueError(
            "retained_maximum_degree must contain the complete source field"
        )
    if represented <= retained:
        raise ValueError(
            "represented_maximum_degree must exceed retained_maximum_degree"
        )
    precision = _precision(precision_bits)

    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    ctx.prec = precision
    try:
        dimension = represented // 2 + 1
        generator = _exact_generator(
            maximum_degree=represented,
            field_coefficients=field,
            persistence_length=persistence,
            arb=arb,
            arb_mat=arb_mat,
        )
        shifted = arb_mat(dimension, dimension)
        lambda_ball = chapter6_enclose_binary64(multiplier)
        for row in range(dimension):
            for column in range(dimension):
                shifted[row, column] = generator[row, column]
            shifted[row, row] -= lambda_ball

        propagator = shifted.exp()
        resolvent = (_identity(dimension, arb, arb_mat) - propagator).inv()
        source = arb_mat(dimension, 1)
        source[0, 0] = arb(1)
        resolvent_source = resolvent * source
        population_matrix = _frechet_population_matrix(
            shifted_generator=shifted,
            resolvent_source=resolvent_source,
            arb_mat=arb_mat,
        )

        molecular = arb(0)
        for index in range(dimension):
            molecular += population_matrix[index, index]
        molecular_lower, molecular_upper = _bounds(molecular)
        if molecular_lower <= 0.0:
            raise RuntimeError(
                "finite molecular density was not enclosed away from zero"
            )

        propagated_source = propagator * resolvent_source
        direct_molecular = arb(0)
        for index in range(dimension):
            direct_molecular += (
                resolvent_source[index, 0]
                * propagated_source[index, 0]
            )
        mass_defect = molecular - direct_molecular

        density_ball = chapter6_enclose_binary64(density)
        molecular_modes = _contract_population_modes(
            population_matrix=population_matrix,
            retained_maximum_degree=retained,
            represented_maximum_degree=represented,
            arb=arb,
        )
        energy_squared = arb(0)
        for degree in range(retained + 2, represented + 1, 2):
            normalized_mode = molecular_modes[degree // 2] / molecular
            energy_squared += (
                arb(2)
                * density_ball
                * _exact_negative_onsager(degree, arb)
                * normalized_mode
                * normalized_mode
            )
        energy = energy_squared.sqrt()
        energy_lower, energy_upper = _bounds(energy)
    finally:
        ctx.prec = previous_precision

    enclosed = bool(
        molecular_lower > 0.0
        and energy_lower >= 0.0
        and math.isfinite(energy_upper)
    )
    return Chapter5WLCArbFiniteRepresentedTail(
        source_maximum_degree=source_degree,
        retained_maximum_degree=retained,
        represented_maximum_degree=represented,
        represented_mode_count=(represented - retained) // 2,
        precision_bits=precision,
        persistence_length=persistence,
        lambda_effective=multiplier,
        prescribed_molecular_density=density,
        finite_molecular_density_lower=molecular_lower,
        finite_molecular_density_upper=molecular_upper,
        finite_molecular_density_direct_nearest=_midpoint(direct_molecular),
        mass_identity_defect_upper=_abs_upper(mass_defect),
        represented_energy_lower=energy_lower,
        represented_energy_upper=energy_upper,
        represented_energy_nearest=_midpoint(energy),
        exact_gaunt_enclosed=True,
        finite_galerkin_residual_enclosed=enclosed,
        infinite_galerkin_transfer_enclosed=False,
        represented_interval_enclosed=False,
        multiplier_precision_sufficient=False,
        source_rectangle_transferred=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status=(
            "chapter5_wlc_finite_galerkin_tail_enclosed"
            if enclosed
            else "chapter5_wlc_finite_galerkin_tail_not_enclosed"
        ),
    )

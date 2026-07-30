"""Coefficientwise fixed-mass multiplier and Legendre-correction majorants."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import _outward_float_upper


@dataclass(frozen=True)
class Chapter6BaseMultiplierShiftBracket:
    """Positive scalar bracket removing the constant tail mass residual."""

    base_mass_residual_upper: float
    mass_susceptibility_lower: float
    third_length_moment_upper: float
    multiplier_shift_lower: float
    multiplier_shift_upper: float
    endpoint_mass_decrease_lower: float
    endpoint_mass_increase_lower: float
    endpoint_susceptibility_lower: float
    mass_monotone_in_multiplier: bool
    susceptibility_transport_enclosed: bool
    two_sided_signed_residual_bracket_enclosed: bool
    monotone_mass_bracket_enclosed: bool
    arb_outward_arithmetic_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.base_mass_residual_upper >= 0.0
            and self.mass_susceptibility_lower > 0.0
            and self.third_length_moment_upper > 0.0
            and self.multiplier_shift_lower
            == -self.multiplier_shift_upper
            and self.multiplier_shift_upper >= 0.0
            and self.endpoint_mass_decrease_lower
            >= self.base_mass_residual_upper
            and self.endpoint_mass_increase_lower
            >= self.base_mass_residual_upper
            and self.endpoint_susceptibility_lower > 0.0
            and self.mass_monotone_in_multiplier
            and self.susceptibility_transport_enclosed
            and self.two_sided_signed_residual_bracket_enclosed
            and self.monotone_mass_bracket_enclosed
            and self.arb_outward_arithmetic_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_base_multiplier_shift_bracket_closed"
        )


@dataclass(frozen=True)
class Chapter6FixedMassMultiplierSchurMajorant:
    """Fourth-order scalar Schur lift after matching the base mass."""

    taylor_order: int
    mass_residual_coefficient_uppers: tuple[float, ...]
    length_moment_coefficient_absolute_uppers: tuple[
        tuple[float, ...],
        ...,
    ]
    mass_susceptibility_lower: float
    molecular_density: float
    multiplier_displacement_coefficient_uppers: tuple[float, ...]
    legendre_correction_coefficient_uppers: tuple[float, ...]
    normalized_c4_correction_upper: float
    base_mass_residual_removed: bool
    susceptibility_schur_recursion_enclosed: bool
    stationary_linear_term_cancelled: bool
    arb_outward_arithmetic_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.taylor_order == 4
            and len(self.mass_residual_coefficient_uppers) == 5
            and self.mass_residual_coefficient_uppers[0] == 0.0
            and len(self.length_moment_coefficient_absolute_uppers) == 4
            and all(
                len(coefficients) == 5
                for coefficients in (
                    self.length_moment_coefficient_absolute_uppers
                )
            )
            and self.mass_susceptibility_lower > 0.0
            and self.molecular_density > 0.0
            and len(self.multiplier_displacement_coefficient_uppers) == 5
            and self.multiplier_displacement_coefficient_uppers[0] == 0.0
            and len(self.legendre_correction_coefficient_uppers) == 5
            and self.normalized_c4_correction_upper >= 0.0
            and all(
                math.isfinite(value) and value >= 0.0
                for value in (
                    *self.mass_residual_coefficient_uppers,
                    *self.multiplier_displacement_coefficient_uppers,
                    *self.legendre_correction_coefficient_uppers,
                    self.normalized_c4_correction_upper,
                )
            )
            and self.base_mass_residual_removed
            and self.susceptibility_schur_recursion_enclosed
            and self.stationary_linear_term_cancelled
            and self.arb_outward_arithmetic_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_fixed_mass_multiplier_schur_majorant_closed"
        )


def _nonnegative_coefficients(
    values: object,
    *,
    name: str,
    expected_length: int,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error
    if len(raw) != expected_length:
        raise ValueError(f"{name} must contain {expected_length} coefficients")
    coefficients = tuple(float(value) for value in raw)
    if any(
        not math.isfinite(value) or value < 0.0 for value in coefficients
    ):
        raise ValueError(f"{name} must contain finite nonnegative values")
    return coefficients


def _positive_real(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _outward_float_lower(value: Any) -> float:
    midpoint, radius, exponent = value.mid_rad_10exp()
    exponent = int(exponent)
    decimal_lower = int(midpoint) - int(radius)
    if exponent >= 0:
        exact_lower = Fraction(decimal_lower * 10**exponent)
    else:
        exact_lower = Fraction(decimal_lower, 10 ** (-exponent))
    lower = float(exact_lower)
    if Fraction.from_float(lower) > exact_lower:
        lower = math.nextafter(lower, -math.inf)
    if not math.isfinite(lower):
        raise ValueError("Arb lower bound must be finite")
    return math.nextafter(lower, -math.inf)


def _arb_nonnegative_upper(value: float, arb: Any) -> Any:
    if value == 0.0:
        return arb(0)
    return chapter6_enclose_binary64(value).upper()


def _arb_positive_lower(value: float) -> Any:
    return chapter6_enclose_binary64(value).lower()


def evaluate_chapter6_base_multiplier_shift_bracket(
    *,
    base_mass_residual_upper: float,
    mass_susceptibility_lower: float,
    third_length_moment_upper: float,
    precision_bits: int = 128,
) -> Chapter6BaseMultiplierShiftBracket:
    """Bracket either sign of the base multiplier shift by monotonicity.

    The supplied residual is an absolute bound, not a signed value. Along a
    scalar multiplier shift ``s``, mass decreases with susceptibility ``L2``.
    Since ``|dL2/ds| <= L3``, both endpoints obey

    ``M(-d)-M(0), M(0)-M(d) >= chi*d-L3*d^2/2``.

    The symmetric interval ``[-d,d]`` therefore contains the corrected base
    multiplier for every residual in the signed interval ``[-E,E]``.
    """

    residual = float(base_mass_residual_upper)
    if not math.isfinite(residual) or residual < 0.0:
        raise ValueError(
            "base_mass_residual_upper must be finite and nonnegative"
        )
    susceptibility = _positive_real(
        mass_susceptibility_lower,
        "mass_susceptibility_lower",
    )
    third_moment = _positive_real(
        third_length_moment_upper,
        "third_length_moment_upper",
    )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        residual_upper_ball = _arb_nonnegative_upper(residual, arb)
        susceptibility_lower_ball = _arb_positive_lower(susceptibility)
        third_moment_upper_ball = _arb_nonnegative_upper(third_moment, arb)
        discriminant = (
            susceptibility_lower_ball * susceptibility_lower_ball
            - arb(2) * third_moment_upper_ball * residual_upper_ball
        )
        if float(discriminant.lower()) <= 0.0:
            raise ValueError("the monotone mass bracket has no positive margin")
        root = (
            arb(0)
            if residual == 0.0
            else (
                arb(2)
                * residual_upper_ball
                / (
                    susceptibility_lower_ball
                    + discriminant.sqrt()
                )
            )
        )
        shift_upper = _outward_float_upper(root)
        vertex_lower = _outward_float_lower(
            susceptibility_lower_ball / third_moment_upper_ball
        )
        if residual > 0.0 and vertex_lower > shift_upper:
            shift_upper = math.nextafter(
                shift_upper
                + (vertex_lower - shift_upper) / float(2**32),
                math.inf,
            )
        for refinement in range(32):
            if shift_upper == 0.0:
                shift_ball = arb(0)
            else:
                shift_ball = chapter6_enclose_binary64(shift_upper)
            mass_decrease = (
                susceptibility_lower_ball * shift_ball
                - third_moment_upper_ball * shift_ball * shift_ball / arb(2)
            )
            endpoint_susceptibility_ball = (
                susceptibility_lower_ball
                - third_moment_upper_ball * shift_ball
            )
            mass_decrease_lower = _outward_float_lower(mass_decrease)
            endpoint_susceptibility = _outward_float_lower(
                endpoint_susceptibility_ball
            )
            enclosed = bool(
                float(
                    (mass_decrease - residual_upper_ball).lower()
                ) >= 0.0
                and float(endpoint_susceptibility_ball.lower()) > 0.0
            )
            if enclosed:
                break
            divisor = float(2 ** max(1, 31 - refinement))
            shift_upper = math.nextafter(
                shift_upper
                + max(0.0, vertex_lower - shift_upper) / divisor,
                math.inf,
            )
    finally:
        ctx.prec = previous
    return Chapter6BaseMultiplierShiftBracket(
        base_mass_residual_upper=residual,
        mass_susceptibility_lower=susceptibility,
        third_length_moment_upper=third_moment,
        multiplier_shift_lower=-shift_upper,
        multiplier_shift_upper=shift_upper,
        endpoint_mass_decrease_lower=mass_decrease_lower,
        endpoint_mass_increase_lower=mass_decrease_lower,
        endpoint_susceptibility_lower=endpoint_susceptibility,
        mass_monotone_in_multiplier=True,
        susceptibility_transport_enclosed=enclosed,
        two_sided_signed_residual_bracket_enclosed=enclosed,
        monotone_mass_bracket_enclosed=enclosed,
        arb_outward_arithmetic_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_base_multiplier_shift_bracket_closed"
            if enclosed
            else "chapter6_base_multiplier_shift_bracket_open"
        ),
    )


def _arb_convolution(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
    arb: Any,
) -> tuple[Any, ...]:
    order = min(len(left), len(right)) - 1
    return tuple(
        sum(
            (
                left[index] * right[coefficient_order - index]
                for index in range(coefficient_order + 1)
            ),
            arb(0),
        )
        for coefficient_order in range(order + 1)
    )


def _arb_power(
    coefficients: tuple[Any, ...],
    exponent: int,
    arb: Any,
) -> tuple[Any, ...]:
    result = (arb(1), arb(0), arb(0), arb(0), arb(0))
    for _ in range(exponent):
        result = _arb_convolution(result, coefficients, arb)
    return result


def evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
    *,
    mass_residual_coefficient_uppers: object,
    length_moment_coefficient_absolute_uppers: object,
    mass_susceptibility_lower: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6FixedMassMultiplierSchurMajorant:
    """Close the fourth-order scalar mass constraint coefficient by coefficient.

    The base mass residual must first be removed, so the multiplier
    displacement ``delta(t)`` has zero constant coefficient. The mass equation
    is then

    ``0 = E + sum_(j>=1) (-delta)^j L_(j+1) / j!``.

    Isolating the positive constant susceptibility gives a triangular Schur
    recursion. Substituting the mass equation into the Legendre correction
    cancels the linear term and leaves, through order four,

    ``-delta^2 L2/2 + delta^3 L3/3 - delta^4 L4/8``.
    """

    residual = _nonnegative_coefficients(
        mass_residual_coefficient_uppers,
        name="mass_residual_coefficient_uppers",
        expected_length=5,
    )
    if residual[0] != 0.0:
        raise ValueError(
            "mass residual constant coefficient must be zero before "
            "the Schur recursion"
        )
    if isinstance(length_moment_coefficient_absolute_uppers, (str, bytes)):
        raise TypeError(
            "length_moment_coefficient_absolute_uppers must be a sequence"
        )
    try:
        raw_moments = tuple(
            length_moment_coefficient_absolute_uppers  # type: ignore[arg-type]
        )
    except TypeError as error:
        raise TypeError(
            "length_moment_coefficient_absolute_uppers must be a sequence"
        ) from error
    if len(raw_moments) != 4:
        raise ValueError(
            "length_moment_coefficient_absolute_uppers must contain "
            "L2 through L5"
        )
    moments = tuple(
        _nonnegative_coefficients(
            values,
            name=f"length_moment_coefficient_absolute_uppers[{index}]",
            expected_length=5,
        )
        for index, values in enumerate(raw_moments)
    )
    susceptibility = _positive_real(
        mass_susceptibility_lower,
        "mass_susceptibility_lower",
    )
    density = _positive_real(molecular_density, "molecular_density")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        residual_balls = tuple(
            _arb_nonnegative_upper(value, arb) for value in residual
        )
        moment_balls = tuple(
            tuple(_arb_nonnegative_upper(value, arb) for value in row)
            for row in moments
        )
        susceptibility_ball = _arb_positive_lower(susceptibility)
        density_ball = _arb_positive_lower(density)
        displacement_balls = [arb(0) for _ in range(5)]
        for coefficient_order in range(1, 5):
            forcing = residual_balls[coefficient_order]
            for moment_order in range(1, coefficient_order + 1):
                forcing += (
                    moment_balls[0][moment_order]
                    * displacement_balls[
                        coefficient_order - moment_order
                    ]
                )
            displacement_tuple_balls = tuple(displacement_balls)
            for exponent in range(2, coefficient_order + 1):
                displacement_power = _arb_power(
                    displacement_tuple_balls,
                    exponent,
                    arb,
                )
                product = _arb_convolution(
                    displacement_power,
                    moment_balls[exponent - 1],
                    arb,
                )
                forcing += product[coefficient_order] / arb(
                    math.factorial(exponent)
                )
            displacement_balls[coefficient_order] = (
                forcing / susceptibility_ball
            ).upper()
        displacement_tuple_balls = tuple(displacement_balls)
        square_l2 = _arb_convolution(
            _arb_power(displacement_tuple_balls, 2, arb),
            moment_balls[0],
            arb,
        )
        cube_l3 = _arb_convolution(
            _arb_power(displacement_tuple_balls, 3, arb),
            moment_balls[1],
            arb,
        )
        fourth_l4 = _arb_convolution(
            _arb_power(displacement_tuple_balls, 4, arb),
            moment_balls[2],
            arb,
        )
        correction_balls = tuple(
            (
                square_l2[order] / arb(2)
                + cube_l3[order] / arb(3)
                + fourth_l4[order] / arb(8)
            ).upper()
            for order in range(5)
        )
        normalized_ball = (
            arb(math.factorial(4))
            * correction_balls[4]
            / density_ball
        )
        displacement_tuple = tuple(
            0.0 if value == 0 else _outward_float_upper(value)
            for value in displacement_tuple_balls
        )
        correction = tuple(
            0.0 if value == 0 else _outward_float_upper(value)
            for value in correction_balls
        )
        normalized = _outward_float_upper(normalized_ball)
        arb_enclosed = bool(
            all(value.is_finite() for value in displacement_tuple_balls)
            and all(value.is_finite() for value in correction_balls)
            and normalized_ball.is_finite()
            and float(susceptibility_ball.lower()) > 0.0
            and float(density_ball.lower()) > 0.0
        )
    finally:
        ctx.prec = previous
    return Chapter6FixedMassMultiplierSchurMajorant(
        taylor_order=4,
        mass_residual_coefficient_uppers=residual,
        length_moment_coefficient_absolute_uppers=moments,
        mass_susceptibility_lower=susceptibility,
        molecular_density=density,
        multiplier_displacement_coefficient_uppers=displacement_tuple,
        legendre_correction_coefficient_uppers=correction,
        normalized_c4_correction_upper=normalized,
        base_mass_residual_removed=True,
        susceptibility_schur_recursion_enclosed=True,
        stationary_linear_term_cancelled=True,
        arb_outward_arithmetic_enclosed=arb_enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_fixed_mass_multiplier_schur_majorant_closed",
    )

@dataclass(frozen=True)
class Chapter6BivariateFixedMassMultiplierSchurMajorant:
    """Count-resolved scalar Schur lift through total order four."""

    maximum_total_order: int
    monomials: tuple[tuple[int, int], ...]
    mass_residual_coefficient_uppers: tuple[float, ...]
    length_moment_coefficient_absolute_uppers: tuple[
        tuple[float, ...],
        ...,
    ]
    mass_susceptibility_lower: float
    multiplier_displacement_coefficient_uppers: tuple[float, ...]
    legendre_correction_coefficient_uppers: tuple[float, ...]
    base_mass_residual_removed: bool
    susceptibility_schur_recursion_enclosed: bool
    stationary_linear_term_cancelled: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        count = (self.maximum_total_order + 1) * (
            self.maximum_total_order + 2
        ) // 2
        return bool(
            self.maximum_total_order == 4
            and len(self.monomials) == count
            and len(self.mass_residual_coefficient_uppers) == count
            and self.mass_residual_coefficient_uppers[0] == 0.0
            and len(self.length_moment_coefficient_absolute_uppers) == 4
            and all(
                len(coefficients) == count
                for coefficients in (
                    self.length_moment_coefficient_absolute_uppers
                )
            )
            and self.mass_susceptibility_lower > 0.0
            and len(self.multiplier_displacement_coefficient_uppers) == count
            and self.multiplier_displacement_coefficient_uppers[0] == 0.0
            and len(self.legendre_correction_coefficient_uppers) == count
            and all(
                math.isfinite(value) and value >= 0.0
                for values in (
                    self.mass_residual_coefficient_uppers,
                    *self.length_moment_coefficient_absolute_uppers,
                    self.multiplier_displacement_coefficient_uppers,
                    self.legendre_correction_coefficient_uppers,
                )
                for value in values
            )
            and self.base_mass_residual_removed
            and self.susceptibility_schur_recursion_enclosed
            and self.stationary_linear_term_cancelled
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_bivariate_fixed_mass_multiplier_schur_majorant_closed"
        )


def _outward_upper(value: float) -> float:
    return 0.0 if value == 0.0 else math.nextafter(value, math.inf)


def _bivariate_convolution(
    left: tuple[float, ...],
    right: tuple[float, ...],
    monomials: tuple[tuple[int, int], ...],
    indices: dict[tuple[int, int], int],
) -> tuple[float, ...]:
    coefficients = []
    for first_order, second_order in monomials:
        terms = []
        for left_index, (left_first, left_second) in enumerate(monomials):
            right_key = (
                first_order - left_first,
                second_order - left_second,
            )
            if right_key in indices:
                terms.append(left[left_index] * right[indices[right_key]])
        coefficients.append(_outward_upper(math.fsum(terms)))
    return tuple(coefficients)


def _bivariate_power(
    coefficients: tuple[float, ...],
    exponent: int,
    monomials: tuple[tuple[int, int], ...],
    indices: dict[tuple[int, int], int],
) -> tuple[float, ...]:
    result = tuple(1.0 if index == 0 else 0.0 for index in range(len(monomials)))
    for _ in range(exponent):
        result = _bivariate_convolution(
            result,
            coefficients,
            monomials,
            indices,
        )
    return result


def evaluate_chapter6_bivariate_fixed_mass_multiplier_schur_majorant(
    *,
    monomials: object,
    mass_residual_coefficient_uppers: object,
    length_moment_coefficient_absolute_uppers: object,
    mass_susceptibility_lower: float,
) -> Chapter6BivariateFixedMassMultiplierSchurMajorant:
    """Close the fixed-mass correction separately by two direction counts."""

    try:
        raw_monomials = tuple(monomials)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("monomials must be a sequence") from error
    expected_monomials = tuple(
        (first, total - first)
        for total in range(5)
        for first in range(total, -1, -1)
    )
    if raw_monomials != expected_monomials:
        raise ValueError("monomials must be the complete order-four triangle")
    monomial_tuple = expected_monomials
    count = len(monomial_tuple)
    indices = {
        monomial: index for index, monomial in enumerate(monomial_tuple)
    }
    residual = _nonnegative_coefficients(
        mass_residual_coefficient_uppers,
        name="mass_residual_coefficient_uppers",
        expected_length=count,
    )
    if residual[0] != 0.0:
        raise ValueError(
            "mass residual constant coefficient must be zero before "
            "the Schur recursion"
        )
    if isinstance(length_moment_coefficient_absolute_uppers, (str, bytes)):
        raise TypeError(
            "length_moment_coefficient_absolute_uppers must be a sequence"
        )
    try:
        raw_moments = tuple(
            length_moment_coefficient_absolute_uppers  # type: ignore[arg-type]
        )
    except TypeError as error:
        raise TypeError(
            "length_moment_coefficient_absolute_uppers must be a sequence"
        ) from error
    if len(raw_moments) != 4:
        raise ValueError(
            "length_moment_coefficient_absolute_uppers must contain "
            "L2 through L5"
        )
    moments = tuple(
        _nonnegative_coefficients(
            values,
            name=f"length_moment_coefficient_absolute_uppers[{index}]",
            expected_length=count,
        )
        for index, values in enumerate(raw_moments)
    )
    susceptibility = _positive_real(
        mass_susceptibility_lower,
        "mass_susceptibility_lower",
    )

    displacement = [0.0] * count
    for coefficient_index, monomial in enumerate(monomial_tuple[1:], start=1):
        total_order = sum(monomial)
        displacement_tuple = tuple(displacement)
        forcing = residual[coefficient_index]
        first_product = _bivariate_convolution(
            displacement_tuple,
            moments[0],
            monomial_tuple,
            indices,
        )
        forcing += first_product[coefficient_index]
        for exponent in range(2, total_order + 1):
            displacement_power = _bivariate_power(
                displacement_tuple,
                exponent,
                monomial_tuple,
                indices,
            )
            product = _bivariate_convolution(
                displacement_power,
                moments[exponent - 1],
                monomial_tuple,
                indices,
            )
            forcing += product[coefficient_index] / math.factorial(exponent)
        displacement[coefficient_index] = _outward_upper(
            forcing / susceptibility
        )
    displacement_tuple = tuple(displacement)

    square_l2 = _bivariate_convolution(
        _bivariate_power(
            displacement_tuple,
            2,
            monomial_tuple,
            indices,
        ),
        moments[0],
        monomial_tuple,
        indices,
    )
    cube_l3 = _bivariate_convolution(
        _bivariate_power(
            displacement_tuple,
            3,
            monomial_tuple,
            indices,
        ),
        moments[1],
        monomial_tuple,
        indices,
    )
    fourth_l4 = _bivariate_convolution(
        _bivariate_power(
            displacement_tuple,
            4,
            monomial_tuple,
            indices,
        ),
        moments[2],
        monomial_tuple,
        indices,
    )
    correction = tuple(
        _outward_upper(
            0.5 * square_l2[index]
            + cube_l3[index] / 3.0
            + fourth_l4[index] / 8.0
        )
        for index in range(count)
    )
    return Chapter6BivariateFixedMassMultiplierSchurMajorant(
        maximum_total_order=4,
        monomials=monomial_tuple,
        mass_residual_coefficient_uppers=residual,
        length_moment_coefficient_absolute_uppers=moments,
        mass_susceptibility_lower=susceptibility,
        multiplier_displacement_coefficient_uppers=displacement_tuple,
        legendre_correction_coefficient_uppers=correction,
        base_mass_residual_removed=True,
        susceptibility_schur_recursion_enclosed=True,
        stationary_linear_term_cancelled=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_bivariate_fixed_mass_multiplier_schur_majorant_closed"
        ),
    )

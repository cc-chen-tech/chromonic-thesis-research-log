"""Coefficientwise fixed-mass multiplier and Legendre-correction majorants."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Chapter6BaseMultiplierShiftBracket:
    """Positive scalar bracket removing the constant tail mass residual."""

    base_mass_residual_upper: float
    mass_susceptibility_lower: float
    third_length_moment_upper: float
    multiplier_shift_lower: float
    multiplier_shift_upper: float
    endpoint_mass_decrease_lower: float
    endpoint_susceptibility_lower: float
    mass_monotone_in_multiplier: bool
    susceptibility_transport_enclosed: bool
    monotone_mass_bracket_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.base_mass_residual_upper >= 0.0
            and self.mass_susceptibility_lower > 0.0
            and self.third_length_moment_upper > 0.0
            and self.multiplier_shift_lower == 0.0
            and self.multiplier_shift_upper >= 0.0
            and self.endpoint_mass_decrease_lower
            >= self.base_mass_residual_upper
            and self.endpoint_susceptibility_lower > 0.0
            and self.mass_monotone_in_multiplier
            and self.susceptibility_transport_enclosed
            and self.monotone_mass_bracket_enclosed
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


def _outward_upper(value: float) -> float:
    return 0.0 if value == 0.0 else math.nextafter(value, math.inf)


def _outward_positive_lower(value: float) -> float:
    return math.nextafter(value, 0.0)


def evaluate_chapter6_base_multiplier_shift_bracket(
    *,
    base_mass_residual_upper: float,
    mass_susceptibility_lower: float,
    third_length_moment_upper: float,
) -> Chapter6BaseMultiplierShiftBracket:
    """Bracket the positive base multiplier shift by monotonicity.

    Along a positive scalar multiplier shift ``s``, mass decreases with
    susceptibility ``L2`` and ``dL2/ds=-L3``. Therefore

    ``M(0)-M(d) >= chi*d-L3*d^2/2``.

    The smaller root of the right-hand side equal to the tail mass residual
    supplies a certified interval containing the corrected base multiplier.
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
    discriminant = susceptibility * susceptibility - 2.0 * third_moment * residual
    if discriminant <= 0.0:
        raise ValueError("the monotone mass bracket has no positive margin")
    root = (
        0.0
        if residual == 0.0
        else 2.0
        * residual
        / (susceptibility + math.sqrt(discriminant))
    )
    shift_upper = _outward_upper(root)
    mass_decrease_lower = _outward_positive_lower(
        susceptibility * shift_upper
        - 0.5 * third_moment * shift_upper * shift_upper
    )
    for _ in range(16):
        if mass_decrease_lower >= residual:
            break
        shift_upper = math.nextafter(shift_upper, math.inf)
        mass_decrease_lower = _outward_positive_lower(
            susceptibility * shift_upper
            - 0.5 * third_moment * shift_upper * shift_upper
        )
    endpoint_susceptibility = _outward_positive_lower(
        susceptibility - third_moment * shift_upper
    )
    enclosed = bool(
        shift_upper <= susceptibility / third_moment
        and mass_decrease_lower >= residual
        and endpoint_susceptibility > 0.0
    )
    return Chapter6BaseMultiplierShiftBracket(
        base_mass_residual_upper=residual,
        mass_susceptibility_lower=susceptibility,
        third_length_moment_upper=third_moment,
        multiplier_shift_lower=0.0,
        multiplier_shift_upper=shift_upper,
        endpoint_mass_decrease_lower=mass_decrease_lower,
        endpoint_susceptibility_lower=endpoint_susceptibility,
        mass_monotone_in_multiplier=True,
        susceptibility_transport_enclosed=enclosed,
        monotone_mass_bracket_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_base_multiplier_shift_bracket_closed"
            if enclosed
            else "chapter6_base_multiplier_shift_bracket_open"
        ),
    )


def _convolution(
    left: tuple[float, ...],
    right: tuple[float, ...],
) -> tuple[float, ...]:
    order = min(len(left), len(right)) - 1
    return tuple(
        _outward_upper(
            math.fsum(
                left[index] * right[coefficient_order - index]
                for index in range(coefficient_order + 1)
            ),
        )
        for coefficient_order in range(order + 1)
    )


def _power(
    coefficients: tuple[float, ...],
    exponent: int,
) -> tuple[float, ...]:
    result = (1.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(exponent):
        result = _convolution(result, coefficients)
    return result


def evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
    *,
    mass_residual_coefficient_uppers: object,
    length_moment_coefficient_absolute_uppers: object,
    mass_susceptibility_lower: float,
    molecular_density: float,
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

    displacement = [0.0] * 5
    for coefficient_order in range(1, 5):
        forcing = residual[coefficient_order]
        for moment_order in range(1, coefficient_order + 1):
            forcing += (
                moments[0][moment_order]
                * displacement[coefficient_order - moment_order]
            )
        displacement_tuple = tuple(displacement)
        for exponent in range(2, coefficient_order + 1):
            displacement_power = _power(displacement_tuple, exponent)
            product = _convolution(
                displacement_power,
                moments[exponent - 1],
            )
            forcing += product[coefficient_order] / math.factorial(exponent)
        displacement[coefficient_order] = _outward_upper(
            forcing / susceptibility
        )
    displacement_tuple = tuple(displacement)

    square_l2 = _convolution(
        _power(displacement_tuple, 2),
        moments[0],
    )
    cube_l3 = _convolution(
        _power(displacement_tuple, 3),
        moments[1],
    )
    fourth_l4 = _convolution(
        _power(displacement_tuple, 4),
        moments[2],
    )
    correction = tuple(
        _outward_upper(
            0.5 * square_l2[order]
            + cube_l3[order] / 3.0
            + fourth_l4[order] / 8.0,
        )
        for order in range(5)
    )
    normalized = _outward_upper(
        math.factorial(4) * correction[4] / density
    )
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
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_fixed_mass_multiplier_schur_majorant_closed",
    )

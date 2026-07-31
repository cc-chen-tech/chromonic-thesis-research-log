"""Arb directional thermodynamics along an affine log-persistence predictor."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import math
import hashlib
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    _arb_box,
    _arb_fraction,
    _bounds,
    _frechet_first,
    _identity,
)
from chromonic.chapter5_wlc_arb_reduced_thermodynamic_center import (
    _exact_onsager,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCArbAffineThermodynamicPredictor:
    """Finite-angular all-length derivative on one affine parameter tube."""

    maximum_degree: int
    retained_field_maximum_degree: int
    precision_bits: int
    log_persistence_half_width: float
    unrepresented_field_operator_norm_upper: float
    mass_residual_interval: tuple[float, float]
    mass_predictor_residual_interval: tuple[float, float]
    multiplier_residual_interval: tuple[float, float]
    common_tangent_residual_interval: tuple[float, float]
    mass_predictor_derivative_interval: tuple[float, float]
    multiplier_predictor_derivative_interval: tuple[float, float]
    common_tangent_predictor_derivative_interval: tuple[float, float]
    fixed_mass_multiplier_predictor_derivative_interval: tuple[float, float]
    fixed_mass_common_tangent_predictor_derivative_interval: tuple[float, float]
    normalized_mass_susceptibility_lower: float
    lambda_remainder_radius: float
    lambda_correction_upper: float
    finite_tail_gap_lower: float
    exact_retained_gaunt_enclosed: bool
    unrepresented_field_enclosed: bool
    affine_direction_correlated: bool
    center_mass_residual_enclosed: bool
    fixed_mass_predictor_close: bool
    scalar_mass_interval_newton: bool
    finite_angular_predictor_enclosed: bool
    continuum_parameter_value_transfer: bool
    continuum_parameter_derivative_transfer: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.maximum_degree >= self.retained_field_maximum_degree >= 2
            and self.maximum_degree % 2 == 0
            and self.retained_field_maximum_degree % 2 == 0
            and self.precision_bits >= 96
            and self.log_persistence_half_width > 0.0
            and self.unrepresented_field_operator_norm_upper >= 0.0
            and self.finite_tail_gap_lower > 0.0
            and self.exact_retained_gaunt_enclosed
            and self.unrepresented_field_enclosed
            and self.affine_direction_correlated
            and self.finite_angular_predictor_enclosed
            and not self.continuum_parameter_value_transfer
            and not self.continuum_parameter_derivative_transfer
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_arb_affine_thermodynamic_predictor_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCArbCenterMassEnclosure:
    """One-process Arb enclosure of the affine predictor's center mass."""

    maximum_degree: int
    retained_field_maximum_degree: int
    precision_bits: int
    field_signature: str
    unrepresented_field_operator_norm_upper: float
    mass_residual_interval: tuple[float, float]
    exact_retained_gaunt_enclosed: bool
    center_mass_residual_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.maximum_degree >= self.retained_field_maximum_degree >= 2
            and self.maximum_degree % 2 == 0
            and self.retained_field_maximum_degree % 2 == 0
            and self.precision_bits >= 96
            and len(self.field_signature) == 64
            and self.unrepresented_field_operator_norm_upper >= 0.0
            and self.mass_residual_interval[0]
            <= self.mass_residual_interval[1]
            and self.exact_retained_gaunt_enclosed
            and self.center_mass_residual_enclosed
            and self.status == "chapter5_wlc_arb_center_mass_enclosed"
        )


def _positive(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real")
    return result


def _nonnegative(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite nonnegative real")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real")
    return result


def _even_degree(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even integer")
    result = int(value)
    if result < minimum or result % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return result


def _vector(value: object, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return result


def _selected_gaunt_matrix(
    *,
    insertion_degree: int,
    maximum_degree: int,
    arb: Any,
    arb_mat: Any,
) -> Any:
    degrees = tuple(range(0, maximum_degree + 1, 2))
    result = arb_mat(len(degrees), len(degrees))
    for row, second in enumerate(degrees):
        lower = abs(insertion_degree - second)
        upper = insertion_degree + second
        for column, third in enumerate(degrees):
            if third < lower or third > upper:
                continue
            integral = _half_range_legendre_triple_wigner(
                insertion_degree,
                second,
                third,
            )
            normalization = arb(
                (2 * insertion_degree + 1)
                * (2 * second + 1)
                * (2 * third + 1)
            ).sqrt()
            result[row, column] = _arb_fraction(integral, arb) * normalization
    return result


def _half_range_legendre_triple_wigner(
    first: int,
    second: int,
    third: int,
) -> Fraction:
    """Exact even-Legendre triple integral from the squared Wigner 3j.

    For even degrees the integrand is even, hence

    ``integral_0^1 P_l P_m P_n = (l m n; 0 0 0)^2``.

    The squared zero-order Wigner symbol is rational and the factorial form
    avoids repeated high-degree polynomial multiplication.
    """

    if min(first, second, third) < 0:
        raise ValueError("Legendre degrees must be nonnegative")
    total = first + second + third
    if total % 2 or max(first, second, third) > total - max(
        first,
        second,
        third,
    ):
        return Fraction(0)
    half = total // 2
    numerator = (
        math.factorial(half) ** 2
        * math.factorial(2 * half - 2 * first)
        * math.factorial(2 * half - 2 * second)
        * math.factorial(2 * half - 2 * third)
    )
    denominator = (
        math.factorial(half - first) ** 2
        * math.factorial(half - second) ** 2
        * math.factorial(half - third) ** 2
        * math.factorial(2 * half + 1)
    )
    return Fraction(numerator, denominator)


def _upper_sum(products: tuple[float, ...]) -> float:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        result = sum(Decimal.from_float(value) for value in products)
    return math.nextafter(float(result), math.inf)


def _field_signature(field: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(field, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def evaluate_chapter5_wlc_arb_center_mass_enclosure(
    *,
    field_coefficients: object,
    nematic_density: float,
    lambda_effective: float,
    persistence_length: float,
    maximum_degree: int,
    retained_field_maximum_degree: int,
    precision_bits: int = 128,
) -> Chapter5WLCArbCenterMassEnclosure:
    """Enclose center mass separately so the L400 affine run stays bounded."""

    degree = _even_degree(maximum_degree, "maximum_degree", 2)
    retained = _even_degree(
        retained_field_maximum_degree,
        "retained_field_maximum_degree",
        2,
    )
    if retained > degree:
        raise ValueError("retained_field_maximum_degree exceeds maximum_degree")
    dimension = degree // 2 + 1
    mode_count = dimension - 1
    retained_count = retained // 2
    field = _vector(field_coefficients, mode_count, "field_coefficients")
    rho_n = _positive(nematic_density, "nematic_density")
    persistence = _positive(persistence_length, "persistence_length")
    multiplier = float(lambda_effective)
    if not math.isfinite(multiplier):
        raise ValueError("lambda_effective must be finite")
    if isinstance(precision_bits, bool) or not isinstance(precision_bits, Integral):
        raise TypeError("precision_bits must be an integer")
    precision = int(precision_bits)
    if precision < 96:
        raise ValueError("precision_bits must be at least 96")
    field_tail = _upper_sum(
        tuple(
            abs(float(field[index])) * math.sqrt(4 * (index + 1) + 1)
            for index in range(retained_count, mode_count)
        )
    )

    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    ctx.prec = precision
    try:
        identity = _identity(dimension, arb, arb_mat)
        gaunts = [
            _selected_gaunt_matrix(
                insertion_degree=2 * (index + 1),
                maximum_degree=degree,
                arb=arb,
                arb_mat=arb_mat,
            )
            for index in range(retained_count)
        ]
        generator = arb_mat(dimension, dimension)
        persistence_ball = chapter6_enclose_binary64(persistence)
        for index in range(dimension):
            angular_degree = 2 * index
            generator[index, index] = -arb(
                angular_degree * (angular_degree + 1)
            ) / (2 * persistence_ball)
        for index, gaunt in enumerate(gaunts):
            generator -= gaunt * chapter6_enclose_binary64(float(field[index]))
        if field_tail > 0.0:
            uncertainty = arb("0", repr(field_tail))
            for row in range(dimension):
                for column in range(dimension):
                    generator[row, column] += uncertainty
        shifted = generator - identity * chapter6_enclose_binary64(multiplier)
        transfer = shifted.exp()
        resolvent = (identity - transfer).inv()
        residual = (
            transfer * resolvent * resolvent
        )[0, 0] / chapter6_enclose_binary64(rho_n) - 1
        residual_interval = _bounds(residual)
    finally:
        ctx.prec = previous_precision

    enclosed = all(math.isfinite(value) for value in residual_interval)
    return Chapter5WLCArbCenterMassEnclosure(
        maximum_degree=degree,
        retained_field_maximum_degree=retained,
        precision_bits=precision,
        field_signature=_field_signature(field),
        unrepresented_field_operator_norm_upper=field_tail,
        mass_residual_interval=residual_interval,
        exact_retained_gaunt_enclosed=True,
        center_mass_residual_enclosed=enclosed,
        status=(
            "chapter5_wlc_arb_center_mass_enclosed"
            if enclosed
            else "chapter5_wlc_arb_center_mass_open"
        ),
    )


def evaluate_chapter5_wlc_arb_affine_thermodynamic_predictor(
    *,
    field_coefficients: object,
    field_log_persistence_tangent: object,
    isotropic_density: float,
    nematic_density: float,
    lambda_effective: float,
    isotropic_density_log_persistence_tangent: float,
    nematic_density_log_persistence_tangent: float,
    lambda_log_persistence_tangent: float,
    persistence_length: float,
    log_persistence_half_width: float,
    maximum_degree: int,
    retained_field_maximum_degree: int,
    baseline_tail_gap_lower: float,
    precision_bits: int = 128,
    center_mass_enclosure: Chapter5WLCArbCenterMassEnclosure | None = None,
    lambda_remainder_radius: float = 0.0,
) -> Chapter5WLCArbAffineThermodynamicPredictor:
    """Enclose the correlated residual derivative on an affine predictor.

    Only the retained field tangent is nonzero.  The complete displayed field
    still enters the off-shell reduced free energy.  Its degrees above the
    retained cutoff enter the transfer generator through the rigorous
    multiplication-operator bound

    ``||sum_l f_l phi_l||_op <= sum_l |f_l| sqrt(2l+1)``.

    The common ``s`` direction is assembled before the Fréchet exponential,
    preserving the cancellation in ``J t + partial_s R``.
    """

    degree = _even_degree(maximum_degree, "maximum_degree", 2)
    retained = _even_degree(
        retained_field_maximum_degree,
        "retained_field_maximum_degree",
        2,
    )
    if retained > degree:
        raise ValueError("retained_field_maximum_degree exceeds maximum_degree")
    dimension = degree // 2 + 1
    mode_count = dimension - 1
    retained_count = retained // 2
    field = _vector(field_coefficients, mode_count, "field_coefficients")
    field_tangent = _vector(
        field_log_persistence_tangent,
        mode_count,
        "field_log_persistence_tangent",
    )
    if np.any(field_tangent[retained_count:] != 0.0):
        raise ValueError("field tangent must vanish above the retained cutoff")
    rho_i = _positive(isotropic_density, "isotropic_density")
    rho_n = _positive(nematic_density, "nematic_density")
    if rho_i >= rho_n:
        raise ValueError("isotropic_density must be below nematic_density")
    multiplier = float(lambda_effective)
    tangents = (
        float(isotropic_density_log_persistence_tangent),
        float(nematic_density_log_persistence_tangent),
        float(lambda_log_persistence_tangent),
    )
    if not math.isfinite(multiplier) or not all(map(math.isfinite, tangents)):
        raise ValueError("multiplier and predictor tangents must be finite")
    persistence = _positive(persistence_length, "persistence_length")
    half_width = _positive(
        log_persistence_half_width,
        "log_persistence_half_width",
    )
    baseline_gap = _positive(
        baseline_tail_gap_lower,
        "baseline_tail_gap_lower",
    )
    if isinstance(precision_bits, bool) or not isinstance(precision_bits, Integral):
        raise TypeError("precision_bits must be an integer")
    precision = int(precision_bits)
    if precision < 96:
        raise ValueError("precision_bits must be at least 96")
    if center_mass_enclosure is not None:
        if not isinstance(center_mass_enclosure, Chapter5WLCArbCenterMassEnclosure):
            raise TypeError("center_mass_enclosure must be a typed certificate")
        if not center_mass_enclosure.closed:
            raise ValueError("center_mass_enclosure must be closed")
        if (
            center_mass_enclosure.maximum_degree != degree
            or center_mass_enclosure.retained_field_maximum_degree != retained
            or center_mass_enclosure.field_signature != _field_signature(field)
        ):
            raise ValueError("center_mass_enclosure does not match the field")
        center_mass = center_mass_enclosure.mass_residual_interval
    else:
        center_mass = None
    lambda_radius = _nonnegative(
        lambda_remainder_radius,
        "lambda_remainder_radius",
    )
    if center_mass is None:
        center_mass = evaluate_chapter5_wlc_arb_center_mass_enclosure(
            field_coefficients=field,
            nematic_density=rho_n,
            lambda_effective=multiplier,
            persistence_length=persistence,
            maximum_degree=degree,
            retained_field_maximum_degree=retained,
            precision_bits=precision,
        ).mass_residual_interval

    tail_products = tuple(
        abs(float(field[index])) * math.sqrt(4 * (index + 1) + 1)
        for index in range(retained_count, mode_count)
    )
    field_tail = _upper_sum(tail_products)
    diffusion_change = math.nextafter(
        degree
        * (degree + 1)
        / (2.0 * persistence)
        * math.expm1(half_width),
        math.inf,
    )
    retained_field_change = _upper_sum(
        tuple(
            abs(float(field_tangent[index]))
            * math.sqrt(4 * (index + 1) + 1)
            * half_width
            for index in range(retained_count)
        )
    )
    multiplier_change = math.nextafter(
        abs(tangents[2]) * half_width,
        math.inf,
    )
    finite_gap = math.nextafter(
        baseline_gap
        - diffusion_change
        - retained_field_change
        - 2.0 * field_tail
        - multiplier_change,
        -math.inf,
    )

    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    ctx.prec = precision
    try:
        s = arb("0", repr(math.nextafter(half_width, math.inf)))
        lp = chapter6_enclose_binary64(persistence) * s.exp()
        rho_i_ball = chapter6_enclose_binary64(rho_i) + s * tangents[0]
        rho_n_ball = chapter6_enclose_binary64(rho_n) + s * tangents[1]
        lambda_ball = (
            chapter6_enclose_binary64(multiplier)
            + s * tangents[2]
            + arb("0", repr(math.nextafter(lambda_radius, math.inf)))
        )
        identity = _identity(dimension, arb, arb_mat)
        kappa = _exact_onsager(degree, arb)
        gaunts = [
            _selected_gaunt_matrix(
                insertion_degree=2 * (index + 1),
                maximum_degree=degree,
                arb=arb,
                arb_mat=arb_mat,
            )
            for index in range(retained_count)
        ]

        generator = arb_mat(dimension, dimension)
        direction = arb_mat(dimension, dimension)
        for index in range(dimension):
            angular_degree = 2 * index
            diffusion = arb(angular_degree * (angular_degree + 1)) / (2 * lp)
            generator[index, index] = -diffusion
            direction[index, index] = diffusion - tangents[2]
        for index, gaunt in enumerate(gaunts):
            coefficient = chapter6_enclose_binary64(float(field[index]))
            tangent = chapter6_enclose_binary64(float(field_tangent[index]))
            generator -= gaunt * (coefficient + tangent * s)
            direction -= gaunt * tangent
        if field_tail > 0.0:
            uncertainty = arb("0", repr(field_tail))
            for row in range(dimension):
                for column in range(dimension):
                    generator[row, column] += uncertainty

        shifted = generator - identity * lambda_ball
        transfer = shifted.exp()
        transfer_s = _frechet_first(shifted, direction, arb_mat)
        resolvent = (identity - transfer).inv()
        resolvent_s = resolvent * transfer_s * resolvent
        aggregate = (resolvent - identity)[0, 0]
        aggregate_s = resolvent_s[0, 0]
        mass_matrix = transfer * resolvent * resolvent
        mass = mass_matrix[0, 0]
        susceptibility = (
            transfer
            * (identity + transfer)
            * resolvent
            * resolvent
            * resolvent
        )[0, 0]
        mass_s = (
            transfer_s * resolvent * resolvent
            + transfer * resolvent_s * resolvent
            + transfer * resolvent * resolvent_s
        )[0, 0]

        field_balls = [
            chapter6_enclose_binary64(float(value))
            + s * float(field_tangent[index])
            for index, value in enumerate(field)
        ]
        excluded_n = rho_n_ball**2 * kappa[0]
        excluded_n_s = 2 * rho_n_ball * tangents[1] * kappa[0]
        for coefficient, tangent, eigenvalue in zip(
            field_balls,
            field_tangent,
            kappa[1:],
        ):
            excluded_n += coefficient**2 / (4 * eigenvalue)
            excluded_n_s += coefficient * float(tangent) / (2 * eigenvalue)
        physical_n = lambda_ball - 2 * rho_n_ball * kappa[0]
        physical_n_s = tangents[2] - 2 * tangents[1] * kappa[0]
        pressure_n = aggregate + excluded_n
        pressure_n_s = aggregate_s + excluded_n_s

        mean_i = (1 + (1 + 4 * rho_i_ball).sqrt()) / 2
        ratio_i = 1 - 1 / mean_i
        lambda_i = -ratio_i.log()
        physical_i = lambda_i - 2 * rho_i_ball * kappa[0]
        aggregate_i = rho_i_ball / mean_i
        pressure_i = aggregate_i + rho_i_ball**2 * kappa[0]
        mean_i_rho = 1 / (1 + 4 * rho_i_ball).sqrt()
        ratio_i_rho = mean_i_rho / mean_i**2
        lambda_i_rho = -ratio_i_rho / ratio_i
        physical_i_s = (
            lambda_i_rho - 2 * kappa[0]
        ) * tangents[0]
        aggregate_i_rho = (
            1 / mean_i - rho_i_ball * mean_i_rho / mean_i**2
        )
        pressure_i_s = (
            aggregate_i_rho + 2 * rho_i_ball * kappa[0]
        ) * tangents[0]

        mass_residual = mass / rho_n_ball - 1
        mass_residual_s = (
            mass_s / rho_n_ball
            - mass * tangents[1] / rho_n_ball**2
        )
        multiplier_residual = physical_i - physical_n
        multiplier_residual_s = physical_i_s - physical_n_s
        pressure_residual = pressure_i - pressure_n
        pressure_residual_s = pressure_i_s - pressure_n_s
        tangent_residual = (
            pressure_residual + rho_n_ball * multiplier_residual
        )
        tangent_residual_s = (
            pressure_residual_s
            + tangents[1] * multiplier_residual
            + rho_n_ball * multiplier_residual_s
        )
        normalized_susceptibility = susceptibility / rho_n_ball
        lambda_derivative_correction = (
            mass_residual_s / normalized_susceptibility
        )
        fixed_mass_multiplier_residual_s = (
            multiplier_residual_s - lambda_derivative_correction
        )
        fixed_mass_tangent_residual_s = (
            tangent_residual_s
            + (mass - rho_n_ball) * lambda_derivative_correction
        )
        intervals = tuple(
            _bounds(value)
            for value in (
                mass_residual,
                multiplier_residual,
                tangent_residual,
                mass_residual_s,
                multiplier_residual_s,
                tangent_residual_s,
                fixed_mass_multiplier_residual_s,
                fixed_mass_tangent_residual_s,
            )
        )
        normalized_susceptibility_interval = _bounds(
            normalized_susceptibility
        )
    finally:
        ctx.prec = previous_precision

    finite = all(
        math.isfinite(endpoint)
        for interval in intervals
        for endpoint in interval
    )
    mass_derivative_abs = max(abs(value) for value in intervals[3])
    mass_charge = math.nextafter(
        mass_derivative_abs * half_width,
        math.inf,
    )
    mass_predictor_interval = (
        math.nextafter(center_mass[0] - mass_charge, -math.inf),
        math.nextafter(center_mass[1] + mass_charge, math.inf),
    )
    fixed_mass_close = bool(
        center_mass is not None
        and max(abs(value) for value in mass_predictor_interval) < 1e-6
    )
    normalized_susceptibility_lower = math.nextafter(
        normalized_susceptibility_interval[0],
        -math.inf,
    )
    if normalized_susceptibility_lower > 0.0:
        lambda_correction = math.nextafter(
            max(abs(value) for value in mass_predictor_interval)
            / normalized_susceptibility_lower,
            math.inf,
        )
    else:
        lambda_correction = math.inf
    scalar_newton = bool(
        fixed_mass_close
        and lambda_radius > 0.0
        and math.isfinite(lambda_correction)
        and lambda_correction < lambda_radius
    )
    enclosed = bool(finite and finite_gap > 0.0)
    return Chapter5WLCArbAffineThermodynamicPredictor(
        maximum_degree=degree,
        retained_field_maximum_degree=retained,
        precision_bits=precision,
        log_persistence_half_width=half_width,
        unrepresented_field_operator_norm_upper=field_tail,
        mass_residual_interval=intervals[0],
        mass_predictor_residual_interval=mass_predictor_interval,
        multiplier_residual_interval=intervals[1],
        common_tangent_residual_interval=intervals[2],
        mass_predictor_derivative_interval=intervals[3],
        multiplier_predictor_derivative_interval=intervals[4],
        common_tangent_predictor_derivative_interval=intervals[5],
        fixed_mass_multiplier_predictor_derivative_interval=intervals[6],
        fixed_mass_common_tangent_predictor_derivative_interval=intervals[7],
        normalized_mass_susceptibility_lower=(
            normalized_susceptibility_lower
        ),
        lambda_remainder_radius=lambda_radius,
        lambda_correction_upper=lambda_correction,
        finite_tail_gap_lower=finite_gap,
        exact_retained_gaunt_enclosed=True,
        unrepresented_field_enclosed=True,
        affine_direction_correlated=True,
        center_mass_residual_enclosed=True,
        fixed_mass_predictor_close=fixed_mass_close,
        scalar_mass_interval_newton=scalar_newton,
        finite_angular_predictor_enclosed=enclosed,
        continuum_parameter_value_transfer=False,
        continuum_parameter_derivative_transfer=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_arb_affine_thermodynamic_predictor_enclosed"
            if enclosed
            else "chapter5_wlc_arb_affine_thermodynamic_predictor_open"
        ),
    )

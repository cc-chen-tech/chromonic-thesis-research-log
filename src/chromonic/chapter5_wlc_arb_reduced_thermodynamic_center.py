"""Arb enclosure of one finite-angular reduced thermodynamic center."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_arb_coexistence import (
    _arb_box,
    _bounds,
    _identity,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _strictly_inside,
)


@dataclass(frozen=True)
class Chapter5WLCArbReducedThermodynamicCenter:
    """Fixed-mass finite-angular multiplier and common-tangent enclosure."""

    maximum_degree: int
    angular_dimension: int
    precision_bits: int
    lambda_domain_interval: tuple[float, float]
    lambda_newton_interval: tuple[float, float]
    mass_at_seed_interval: tuple[float, float]
    mass_at_newton_interval: tuple[float, float]
    aggregate_density_interval: tuple[float, float]
    multiplier_residual_interval: tuple[float, float]
    pressure_residual_interval: tuple[float, float]
    common_tangent_residual_interval: tuple[float, float]
    generator_field_consistent: bool
    fixed_mass_lambda_enclosed: bool
    mass_constraint_enclosed: bool
    reduced_free_energy_identity_applied: bool
    finite_angular_center_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.maximum_degree >= 2
            and self.maximum_degree % 2 == 0
            and self.angular_dimension == self.maximum_degree // 2 + 1
            and self.precision_bits >= 96
            and self.generator_field_consistent
            and self.fixed_mass_lambda_enclosed
            and self.mass_constraint_enclosed
            and self.reduced_free_energy_identity_applied
            and self.finite_angular_center_enclosed
            and self.status
            == "chapter5_wlc_arb_reduced_thermodynamic_center_enclosed"
        )


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _precision(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("precision_bits must be an integer")
    result = int(value)
    if result < 96:
        raise ValueError("precision_bits must be at least 96")
    return result


def _arb_fraction(value: Fraction, arb: Any) -> Any:
    return arb(value.numerator) / arb(value.denominator)


def _exact_onsager(maximum_degree: int, arb: Any) -> tuple[Any, ...]:
    values = []
    for degree in range(0, maximum_degree + 1, 2):
        if degree == 0:
            values.append(arb.pi() / 4)
            continue
        n = degree // 2
        magnitude = Fraction(
            math.factorial(2 * n) * math.factorial(2 * n - 2),
            2 ** (4 * n + 1)
            * math.factorial(n) ** 2
            * math.factorial(n - 1)
            * math.factorial(n + 1),
        )
        values.append(-arb.pi() * _arb_fraction(magnitude, arb))
    return tuple(values)


def _population_moments(
    generator: Any,
    lambda_ball: Any,
    identity: Any,
) -> tuple[Any, Any, Any]:
    shifted = generator - identity * lambda_ball
    transfer = shifted.exp()
    resolvent = (identity - transfer).inv()
    aggregate = (resolvent - identity)[0, 0]
    mass = (transfer * resolvent * resolvent)[0, 0]
    susceptibility = (
        transfer
        * (identity + transfer)
        * resolvent
        * resolvent
        * resolvent
    )[0, 0]
    return aggregate, mass, susceptibility


def evaluate_chapter5_wlc_arb_reduced_thermodynamic_center(
    *,
    generator: object,
    field_coefficients: object,
    lambda_effective: float,
    nematic_molecular_density: float,
    isotropic_molecular_density: float,
    precision_bits: int = 160,
    lambda_domain_radius: float = 1e-8,
) -> Chapter5WLCArbReducedThermodynamicCenter:
    """Enclose the finite-angular fixed-mass thermodynamic seed.

    The reduced source functional uses

    ``Pi_N = aggregate + rho_N^2 kappa_0
             + sum_l field_l^2/(4 kappa_l)``.

    This is the fixed-mass reduced-free-energy identity, not an independent
    pressure cancellation.  It is valid off the stationary source and
    therefore supplies the correct common-tangent seed for the subsequent
    source-displacement theorem.
    """

    matrix = np.asarray(generator, dtype=float)
    field = np.asarray(field_coefficients, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] < 2
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
        or not np.allclose(matrix, matrix.T, rtol=0.0, atol=2e-13)
    ):
        raise ValueError("generator must be a finite symmetric square matrix")
    if (
        field.ndim != 1
        or field.size != matrix.shape[0] - 1
        or np.any(~np.isfinite(field))
    ):
        raise ValueError(
            "field_coefficients must match the nonconstant generator dimension"
        )
    multiplier = _finite(lambda_effective, "lambda_effective")
    rho_n = _positive(
        nematic_molecular_density,
        "nematic_molecular_density",
    )
    rho_i = _positive(
        isotropic_molecular_density,
        "isotropic_molecular_density",
    )
    if rho_i >= rho_n:
        raise ValueError("isotropic density must be below nematic density")
    precision = _precision(precision_bits)
    lambda_radius = _positive(
        lambda_domain_radius,
        "lambda_domain_radius",
    )
    maximum_degree = 2 * (matrix.shape[0] - 1)
    consistent = bool(
        np.allclose(
            matrix[0, 1:],
            -field,
            rtol=0.0,
            atol=2e-13,
        )
    )
    if not consistent:
        raise ValueError("generator first row and field_coefficients disagree")

    arb, arb_mat, ctx = _load_flint()
    old_precision = ctx.prec
    ctx.prec = precision
    try:
        generator_ball = _arb_matrix_from_binary64(matrix, arb_mat)
        identity = _identity(matrix.shape[0], arb, arb_mat)
        lambda_seed = chapter6_enclose_binary64(multiplier)
        lambda_domain = _arb_box(multiplier, lambda_radius, arb)
        rho_n_ball = chapter6_enclose_binary64(rho_n)
        rho_i_ball = chapter6_enclose_binary64(rho_i)

        _, mass_seed, _ = _population_moments(
            generator_ball,
            lambda_seed,
            identity,
        )
        _, _, susceptibility_domain = _population_moments(
            generator_ball,
            lambda_domain,
            identity,
        )
        if float(susceptibility_domain.lower()) <= 0.0:
            raise RuntimeError("mass susceptibility is not enclosed as positive")
        lambda_newton = (
            lambda_seed
            + (mass_seed - rho_n_ball) / susceptibility_domain
        )
        fixed_mass = _strictly_inside(lambda_newton, lambda_domain)
        aggregate, mass_newton, _ = _population_moments(
            generator_ball,
            lambda_newton,
            identity,
        )
        mass_bounds = _bounds(mass_newton)
        rho_n_bounds = _bounds(rho_n_ball)
        mass_enclosed = bool(
            mass_bounds[0] <= rho_n_bounds[0]
            and rho_n_bounds[1] <= mass_bounds[1]
        )

        kappa = _exact_onsager(maximum_degree, arb)
        excluded_n = rho_n_ball**2 * kappa[0]
        for coefficient, eigenvalue in zip(field, kappa[1:]):
            if float(coefficient) == 0.0:
                continue
            field_ball = chapter6_enclose_binary64(float(coefficient))
            excluded_n += field_ball**2 / (4 * eigenvalue)
        physical_n = lambda_newton - 2 * rho_n_ball * kappa[0]
        pressure_n = aggregate + excluded_n

        mean_i = (1 + (1 + 4 * rho_i_ball).sqrt()) / 2
        ratio_i = 1 - 1 / mean_i
        lambda_i = -ratio_i.log()
        physical_i = lambda_i - 2 * rho_i_ball * kappa[0]
        aggregate_i = rho_i_ball / mean_i
        excluded_i = rho_i_ball**2 * kappa[0]
        pressure_i = aggregate_i + excluded_i

        multiplier_residual = physical_i - physical_n
        pressure_residual = pressure_i - pressure_n
        tangent_residual = (
            pressure_residual + rho_n_ball * multiplier_residual
        )
    finally:
        ctx.prec = old_precision

    result_intervals = (
        _bounds(multiplier_residual),
        _bounds(pressure_residual),
        _bounds(tangent_residual),
    )
    finite_thermodynamics = all(
        math.isfinite(endpoint)
        for interval in result_intervals
        for endpoint in interval
    )
    enclosed = bool(
        fixed_mass
        and mass_enclosed
        and consistent
        and finite_thermodynamics
    )
    return Chapter5WLCArbReducedThermodynamicCenter(
        maximum_degree=maximum_degree,
        angular_dimension=matrix.shape[0],
        precision_bits=precision,
        lambda_domain_interval=_bounds(lambda_domain),
        lambda_newton_interval=_bounds(lambda_newton),
        mass_at_seed_interval=_bounds(mass_seed),
        mass_at_newton_interval=mass_bounds,
        aggregate_density_interval=_bounds(aggregate),
        multiplier_residual_interval=result_intervals[0],
        pressure_residual_interval=result_intervals[1],
        common_tangent_residual_interval=result_intervals[2],
        generator_field_consistent=consistent,
        fixed_mass_lambda_enclosed=fixed_mass,
        mass_constraint_enclosed=mass_enclosed,
        reduced_free_energy_identity_applied=True,
        finite_angular_center_enclosed=enclosed,
        status=(
            "chapter5_wlc_arb_reduced_thermodynamic_center_enclosed"
            if enclosed
            else "chapter5_wlc_arb_reduced_thermodynamic_center_open"
        ),
    )
